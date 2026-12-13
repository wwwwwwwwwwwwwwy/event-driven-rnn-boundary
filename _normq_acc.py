"""第三关：无排序版能不能学会（H=1024，900 步，3 seeds）。"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, STEPS, LR, CLIP, BATCH = 1024, 900, 5e-4, 1.0, 64
torch.set_num_threads(int(os.environ.get("THREADS", "6")))
task = tasks2.get("mqar4")
PATH = "results/normq_acc.json"

def train(arch, seed):
    torch.manual_seed(seed)
    m, _ = models2.build(arch, task.n_in, H)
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
            "union": round(float(ex["union_frac"]), 4),
            "pair": round(float(ex["pair_rate"]), 5)}

out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
have = {(r["arch"], r["seed"]) for r in out}
print("对照：排序版 eventb 0.288±0.018 @ 并集 9.87%%；dense 0.312；随机 0.0625")
for seed in range(3):
    if ("eventn@0.002", seed) in have:
        continue
    r = train("eventn@0.002", seed)
    out.append(r)
    io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
    print("  seed%d  acc %.3f  并集 %.2f%%  率 %.3f%%"
          % (seed, r["acc"], 100 * r["union"], 100 * r["pair"]), flush=True)

rs = [r for r in out if r["arch"] == "eventn@0.002"]
if rs:
    print("\neventn@0.002 n=%d  acc %.3f±%.3f  并集 %.2f%%"
          % (len(rs), np.mean([r["acc"] for r in rs]),
             np.std([r["acc"] for r in rs], ddof=1),
             100 * np.mean([r["union"] for r in rs])))
print("NORMQ_ACC_OK")
