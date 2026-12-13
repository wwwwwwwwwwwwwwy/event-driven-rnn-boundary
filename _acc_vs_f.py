"""精度 vs 放电率：U 形曲线的最优点（f=0.0005）值不值得用？

H=1024，900 步，每档 3 seeds，事件臂用 eventt（与 eventh 数值逐位相同，但快 6~15%）。
输出 results/acc_vs_f.json，可画 Pareto 曲线（acc vs 每步耗时）。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, STEPS, LR, CLIP, BATCH = 1024, 900, 5e-4, 1.0, 64
SEEDS = int(os.environ.get("SEEDS", "3"))
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
torch.set_flush_denormal(True)
task = tasks2.get("mqar4")
FS = [0.0002, 0.0005, 0.001, 0.002, 0.005]
PATH = "results/acc_vs_f.json"


def train(arch, seed):
    torch.manual_seed(seed)
    m, _ = models2.build(arch, task.n_in, H, record=True)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=LR)
    lossf = nn.CrossEntropyLoss()
    rng = np.random.default_rng(7 + seed)
    for _ in range(STEPS):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), CLIP)
        opt.step()
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    ex = m.extra()
    return {"arch": arch, "seed": seed, "acc": round(acc, 4),
            "pair": round(ex["pair_rate"], 5), "union": round(ex["union_frac"], 4),
            "segments": ex["segments"]}


out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
have = {(r["arch"], r["seed"]) for r in out}
for f in FS:
    arch = "eventt@%g" % f
    for seed in range(SEEDS):
        if (arch, seed) in have:
            continue
        r = train(arch, seed)
        out.append(r)
        io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
        print("  %-14s seed%d  acc %.3f  率 %.3f%%  并集 %.2f%%"
              % (arch, seed, r["acc"], 100 * r["pair"], 100 * r["union"]), flush=True)

print("\n目标随机 0.0625；稠密 0.312（900 步）")
print("%-10s %-8s %-8s %-8s" % ("f_target", "实测率", "acc", "并集"))
for f in FS:
    arch = "eventt@%g" % f
    rs = [r for r in out if r["arch"] == arch]
    if not rs:
        continue
    print("%-10g %-8s %.3f±%.3f  %.2f%%"
          % (f, "%.3f%%" % (100 * np.mean([r["pair"] for r in rs])),
             np.mean([r["acc"] for r in rs]), np.std([r["acc"] for r in rs], ddof=1),
             100 * np.mean([r["union"] for r in rs])))
print("ACC_VS_F_OK")
