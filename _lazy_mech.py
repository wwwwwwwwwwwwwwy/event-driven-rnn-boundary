"""机制 + 扫周期：阈值惯性的精度增益从哪来？

记录 R=1 与 R=2 每步的放电率与并集，比较它们的稳定性（块间 CV）。
同时扫 R=1/2/3/4，找最优周期。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models_lazy, tasks2

H, STEPS, LR, BATCH = 1024, 900, 5e-4, 64
SEEDS = int(os.environ.get("SEEDS", "3"))
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
torch.set_flush_denormal(True)
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
PATH = "results/lazy_mech.json"


def run(R, seed):
    torch.manual_seed(seed)
    m = models_lazy.EventLazyRNN(task.n_in, H, R=R, lazy_mode="thr" if R > 1 else "full",
                                 record=True)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=LR)
    rng = np.random.default_rng(7 + seed)
    pairs, unions = [], []
    for step in range(STEPS):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        ex = m.extra()
        pairs.append(ex["pair_rate"])
        unions.append(ex["union_frac"])
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    p = np.array(pairs[100:])
    u = np.array(unions[100:])
    return {"R": R, "seed": seed, "acc": round(acc, 4),
            "pair_mean": round(float(p.mean()), 5),
            "pair_cv": round(float(p.std(ddof=1) / p.mean()), 4),
            "union_mean": round(float(u.mean()), 4),
            "union_cv": round(float(u.std(ddof=1) / u.mean()), 4)}


out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
have = {(r["R"], r["seed"]) for r in out}
for R in (1, 2, 3, 4):
    for seed in range(SEEDS):
        if (R, seed) in have:
            continue
        r = run(R, seed)
        out.append(r)
        io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
        print("  R=%d seed%d  acc %.3f  率 %.3f%% (CV %.1f%%)  并集 %.2f%% (CV %.1f%%)"
              % (R, seed, r["acc"], 100 * r["pair_mean"], 100 * r["pair_cv"],
                 100 * r["union_mean"], 100 * r["union_cv"]), flush=True)

print("\n%-4s %-14s %-16s %-16s" % ("R", "acc", "放电率 (CV)", "并集 (CV)"))
for R in (1, 2, 3, 4):
    rs = [r for r in out if r["R"] == R]
    if not rs:
        continue
    print("%-4d %.3f±%.3f    %.3f%% (%.1f%%)     %.2f%% (%.1f%%)"
          % (R, np.mean([r["acc"] for r in rs]), np.std([r["acc"] for r in rs], ddof=1),
             100 * np.mean([r["pair_mean"] for r in rs]),
             100 * np.mean([r["pair_cv"] for r in rs]),
             100 * np.mean([r["union_mean"] for r in rs]),
             100 * np.mean([r["union_cv"] for r in rs])))
print("MECH_OK")
