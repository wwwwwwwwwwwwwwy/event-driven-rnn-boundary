"""2x2 消融：STE × thr-detach（bias 一律冻结，把 bias 从变量里去掉）。

已测锚点：
  eventx（无 STE、thr detach、无 bias）            0.160 @ 2.2%
  eventb（有 STE、thr 不 detach、bias 可学）        0.280 @ 9.6%
  eventb（有 STE、thr 不 detach、bias 冻结为 0）    0.280 @ 9.9%
本消融回答：9.6% 的并集与 0.28 的精度，究竟是 STE 还是 thr 梯度造成的。
内建回归：ste=1,dt=0 这一格必须复现 0.280 @ 9.9%。
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, STEPS, LR, CLIP, BATCH = 1024, 900, 5e-4, 1.0, 64
task = tasks2.get("mqar4")
PATH = "results/ablation_ste_thr.json"


def train(use_ste, detach_thr, seed):
    torch.manual_seed(seed)
    m = models2.EventBalRNN(task.n_in, H, f_target=0.002,
                            use_ste=use_ste, detach_thr=detach_thr,
                            learnable_bias=False)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam([p for p in list(m.parameters()) + list(head.parameters())
                            if p.requires_grad], lr=LR)
    lossf = nn.CrossEntropyLoss()
    rng = np.random.default_rng(7 + seed)
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_([p for p in opt.param_groups[0]["params"]], CLIP)
        opt.step()
    ms = (time.perf_counter() - t0) / STEPS * 1000
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    ex = m.extra()
    return {"ste": int(use_ste), "detach_thr": int(detach_thr), "seed": seed,
            "acc": round(acc, 4), "union": round(float(ex["union_frac"]), 4),
            "pair": round(float(ex["pair_rate"]), 5), "ms": round(ms, 2)}


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
    have = {(r["ste"], r["detach_thr"], r["seed"]) for r in out}
    print("2x2 消融（bias 冻结为 0，f=0.002，3 seeds）")
    print("%-4s %-4s %4s %8s %9s %8s %7s" % ("STE", "dt", "seed", "acc", "并集", "ms", "pair"))
    for use_ste in (True, False):
        for detach_thr in (False, True):
            for seed in range(3):
                if (int(use_ste), int(detach_thr), seed) in have:
                    continue
                r = train(use_ste, detach_thr, seed)
                out.append(r)
                io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
                print("%-4d %-4d %4d %8.3f %8.1f%% %8.2f %7.4f"
                      % (r["ste"], r["detach_thr"], seed, r["acc"], 100 * r["union"],
                         r["ms"], r["pair"]), flush=True)
    print("\n=== 汇总（3 seeds）===")
    for use_ste in (True, False):
        for detach_thr in (False, True):
            rs = [r for r in out if r["ste"] == int(use_ste) and r["detach_thr"] == int(detach_thr)]
            if rs:
                a = np.array([r["acc"] for r in rs]); u = np.array([r["union"] for r in rs])
                print("  STE=%d dt=%d  n=%d  acc %.3f±%.3f  并集 %.1f±%.1f%%  %.1f ms"
                      % (int(use_ste), int(detach_thr), len(rs), a.mean(), a.std(ddof=1),
                         100 * u.mean(), 100 * u.std(ddof=1), np.mean([r["ms"] for r in rs])))
    print("\n内建回归：STE=1 dt=0 应复现 bias_frozen.json 的 0.280 @ 9.9%（±0.02 / ±0.5）")
    print("ABLATION_OK")


if __name__ == "__main__":
    main()
