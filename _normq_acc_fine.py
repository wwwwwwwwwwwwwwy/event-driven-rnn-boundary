"""第四关：排除「精度高是因为实际放电率偏高」这个混杂。

eventn 在 f_target=0.002 下的实际率是 0.225~0.236%（比目标高 12~18%），
而排序版是精确 0.200%。这里把目标调到 0.0017，看实际率能否落到 0.20% 附近，
以及在同等实际率下精度还剩多少。
另外补 2 个 seed（n=5）以对齐 dense 的 5 seeds。
"""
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
    tail = []
    for step in range(STEPS):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), CLIP)
        opt.step()
        if step >= STEPS - 100 and getattr(m, "_p", None):
            pass
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    ex = m.extra()
    return {"arch": arch, "seed": seed, "acc": round(acc, 4),
            "union": round(float(ex["union_frac"]), 4),
            "pair": round(float(ex["pair_rate"]), 5),
            "z": ex.get("z")}

out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
have = {(r["arch"], r["seed"]) for r in out}

PLAN = [("eventn@0.002", 3), ("eventn@0.002", 4),
        ("eventn@0.0017", 0), ("eventn@0.0017", 1), ("eventn@0.0017", 2)]
for arch, seed in PLAN:
    if (arch, seed) in have:
        continue
    r = train(arch, seed)
    out.append(r)
    io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
    print("  %-16s seed%d  acc %.3f  并集 %.2f%%  实测率 %.3f%%"
          % (arch, seed, r["acc"], 100 * r["union"], 100 * r["pair"]), flush=True)

print("\n=== 汇总 ===")
for arch in ("eventn@0.002", "eventn@0.0017"):
    rs = [r for r in out if r["arch"] == arch]
    if rs:
        print("%-16s n=%d  acc %.3f±%.3f  并集 %.2f%%  实测率 %.3f%%"
              % (arch, len(rs), np.mean([r["acc"] for r in rs]),
                 np.std([r["acc"] for r in rs], ddof=1) if len(rs) > 1 else 0,
                 100 * np.mean([r["union"] for r in rs]),
                 100 * np.mean([r["pair"] for r in rs])))
print("FINE_OK")
