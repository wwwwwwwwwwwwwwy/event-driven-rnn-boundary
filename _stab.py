"""eventt 长训练数值稳定性监控：只记录 union / max|u| / inf-nan 计数，不计时。

假设：u = lam*u + W_in(x) + h@W.t() 只在 mask 为真的位置清零，
      其余位置累积到 1/(1-lam)=5 倍稳态。若某位置持续同号增长，
      长训练后出现 inf；inf 使 span=inf、edges 全 inf、bucketize 全落 0 箱，
      k=0、阈值=min(a)、并集塌到 100%。
"""
import io, json, os, sys
import numpy as np, torch, torch.nn as nn
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
torch.set_flush_denormal(True)
B = 64
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
H = int(os.environ.get("H", "2048"))
STEPS = int(os.environ.get("STEPS", "1920"))
EVERY = int(os.environ.get("EVERY", "60"))
ARM = os.environ.get("EVENT_ARM", "eventt@0.002")

torch.manual_seed(0)
m, _ = models2.build(ARM, task.n_in, H, record=True)
head = nn.Linear(H, task.n_classes)
params = list(m.parameters()) + list(head.parameters())
opt = torch.optim.Adam(params, lr=5e-4)
rng = np.random.default_rng(1234)

rows = []
for step in range(1, STEPS + 1):
    xb, yb = task.make_batch(B, rng)
    opt.zero_grad(set_to_none=True)
    o = m(xb)
    lg = head(torch.stack([o[t] for t in task.out_steps], 1))
    loss = lossf(lg[:, 0], yb[:, 0])
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()

    if step % EVERY == 0 or step == 1:
        m.eval()
        with torch.no_grad():
            xb2, yb2 = task.make_batch(B, rng)
            o2 = m(xb2)
            hh = torch.stack(o2, 0)
            lg2 = head(torch.stack([o2[t] for t in task.out_steps], 1))
            acc = float((lg2[:, 0].argmax(1) == yb2[:, 0]).float().mean())
            # u 的代理：用同一批算一次 W_in，再叠加当前 h 的贡献上界
            u0 = m.W_in(xb2[:, 0])
            peak = float(hh.abs().max())
            n_inf = int(torch.isinf(hh).sum())
            n_nan = int(torch.isnan(hh).sum())
            hu = m.W_in(xb2).abs().max()
        m.train()
        ex = m.extra()
        rows.append({"step": step, "union": round(ex["union_frac"], 5),
                     "pair": round(ex["pair_rate"], 6), "z": round(ex["z"], 3),
                     "peak_h": peak, "inf_h": n_inf, "nan_h": n_nan,
                     "max_Win_out": float(hu), "loss": round(float(loss), 4),
                     "acc": round(acc, 4), "gn": round(float(gn), 4)})
        print("step %4d  union %.4f  pair %.5f  z %6.3f  peak|h| %.3e  inf %d  nan %d  |Win|max %.3e  loss %.4f  acc %.4f  gn %.3f"
              % (step, ex["union_frac"], ex["pair_rate"], ex["z"], peak, n_inf, n_nan,
                 float(hu), float(loss), acc, float(gn)), flush=True)
        if n_inf or n_nan:
            print("    !! 出现 inf/nan，停止", flush=True)
            break

out = "results/stab_%s_h%d.json" % (ARM.replace("@", "_"), H)
io.open(out, "w", encoding="utf-8").write(json.dumps(
    {"H": H, "arm": ARM, "steps": STEPS, "every": EVERY, "rows": rows},
    indent=1, ensure_ascii=False))
print("STAB_OK ->", out.replace("\\", "/"))
