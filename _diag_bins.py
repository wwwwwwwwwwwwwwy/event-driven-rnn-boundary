"""诊断 eventt 的 64 箱预算在 H=2048/512 上为什么塌到并集 100%。

只回答一件事：a=|u| 的分布在训练后是否挤进第一箱，
以及这是"神经元死光"还是"分布重尾但第一箱超载"。
不做精确计时，可与其它任务并存。
"""
import io, os, sys
import numpy as np, torch, torch.nn as nn
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
torch.set_flush_denormal(True)

B, STEPS = 64, 60
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()


def diag(H):
    torch.manual_seed(0)
    m, _ = models2.build("eventt@0.002", task.n_in, H, record=True)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
    rng = np.random.default_rng(1234)

    for _ in range(STEPS):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()

    ex = m.extra()
    print("H=%-5d  union %.4f  pair %.4f  z %.3f  segments %.0f"
          % (H, ex["union_frac"], ex["pair_rate"], ex["z"], ex["segments"]), flush=True)

    m.eval()
    with torch.no_grad():
        xb, yb = task.make_batch(B, rng)
        # t=0 时 h=0，u 就是 W_in(x[:,0])，没有历史项干扰
        u = m.W_in(xb[:, 0])
        a = u.abs().flatten()
        n = a.numel()
        lo, hi = a.min(), a.max()
        span = (hi - lo).clamp(min=1e-6)
        edges = lo + span * (torch.arange(m.bins + 1, dtype=torch.float32) / m.bins)
        b = torch.bucketize(a, edges)
        cnt = torch.bincount(b, minlength=m.bins + 2)[: m.bins + 1]
        cum = torch.cumsum(cnt, 0)
        target = (1.0 - m.f_target) * n
        k = int((cum < target).sum().clamp(max=m.bins))
        print("    t=0  a: min %.3e  max %.3e  median %.3e  nonzero %.4f"
              % (float(lo), float(hi), float(a.median()), float((a > 0).float().mean())))
        print("    cnt[0]=%d (%.4f of n)  cnt[1]=%d  cnt[2]=%d  -> k=%d  thr=edges[k]=%s"
              % (int(cnt[0]), float(cnt[0]) / n, int(cnt[1]), int(cnt[2]), k,
                 ("%.3e" % float(edges[k])) if k <= m.bins else "OOB"))
        print("    mask.mean 若 thr=min  -> %.4f" % float((a >= lo).float().mean()))

        # 训练后权重是否整体塌缩
        wa = m.W.detach().abs()
        print("    W: |w|<1e-6 占 %.4f   max %.3e   mean %.3e"
              % (float((wa < 1e-6).float().mean()), float(wa.max()), float(wa.mean())))
        out = m(xb)
        hh = torch.stack(out, 0)
        print("    h: 全 0 比例 %.4f   |h| 均值 %.3e" % (float((hh == 0).float().mean()), float(hh.abs().mean())))


for H in (int(v) for v in sys.argv[1:] or ["2048", "512"]):
    diag(H)
print("DIAG_OK")
