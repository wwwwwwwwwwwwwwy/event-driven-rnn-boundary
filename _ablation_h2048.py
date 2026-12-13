"""§1c 的 2×2 消融在 H=2048 上重做：结论会不会随宽度变？

§1c 只在 H=1024 上做过，限制里写着「没有测更长训练或更大宽度」。
acc 不依赖机器速度，所以即使在 Blender 抢占 CPU 的情况下也能跑。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H = int(os.environ.get("H", "2048"))
STEPS = int(os.environ.get("STEPS", "900"))
SEEDS = int(os.environ.get("SEEDS", "1"))
LR, CLIP, BATCH = 5e-4, 1.0, 64
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
torch.set_flush_denormal(True)
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
PATH = "results/ablation_h%d.json" % H
CELLS = [(True, True, "STE 有 / thr 带梯度"), (True, False, "STE 有 / thr detach"),
         (False, True, "STE 无 / thr 带梯度"), (False, False, "STE 无 / thr detach")]


def run(ste, keep_thr, seed):
    torch.manual_seed(seed)
    m = models2.EventBalRNN(task.n_in, H, f_target=0.002, use_ste=ste,
                            detach_thr=not keep_thr, learnable_bias=False)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=LR)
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
    return {"ste": ste, "keep_thr": keep_thr, "seed": seed, "acc": round(acc, 4),
            "union": round(float(ex["union_frac"]), 4),
            "pair": round(float(ex["pair_rate"]), 5)}


out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
have = {(r["ste"], r["keep_thr"], r["seed"]) for r in out}
for ste, keep_thr, label in CELLS:
    for seed in range(SEEDS):
        if (ste, keep_thr, seed) in have:
            continue
        r = run(ste, keep_thr, seed)
        out.append(r)
        io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
        print("  %-22s seed%d  acc %.3f  并集 %.2f%%  率 %.3f%%"
              % (label, seed, r["acc"], 100 * r["union"], 100 * r["pair"]), flush=True)

print("\nH=%d，%d 步，%d seeds：" % (H, STEPS, SEEDS))
for ste, keep_thr, label in CELLS:
    rs = [r for r in out if r["ste"] == ste and r["keep_thr"] == keep_thr]
    if not rs:
        continue
    print("  %-22s acc %.3f±%.3f  并集 %.2f%%"
          % (label, np.mean([r["acc"] for r in rs]),
             np.std([r["acc"] for r in rs], ddof=1) if len(rs) > 1 else 0.0,
             100 * np.mean([r["union"] for r in rs])))
print("ABLATION_H2048_OK")
