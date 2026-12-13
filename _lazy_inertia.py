"""验证「阈值惯性提升精度」：900 步、5 seeds，对比每步更新（R=1）与每 2 步（R=2 thr），
并加 eventt 作第三方对照（eventt 也是每步更新）。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, models_lazy, tasks2

H, STEPS, LR, BATCH = 1024, 900, 5e-4, 64
SEEDS = int(os.environ.get("SEEDS", "5"))
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
torch.set_flush_denormal(True)
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
PATH = "results/lazy_inertia.json"


def mk(kind, R, seed):
    torch.manual_seed(seed)
    if kind == "eventt":
        return models2.build("eventt@0.002", task.n_in, H)[0]
    return models_lazy.EventLazyRNN(task.n_in, H, R=R, lazy_mode="thr" if R > 1 else "full")


def run(kind, R, seed):
    m = mk(kind, R, seed)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=LR)
    rng = np.random.default_rng(7 + seed)
    for _ in range(STEPS):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    return {"kind": kind, "R": R, "seed": seed, "acc": round(acc, 4)}


out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
have = {(r["kind"], r["R"], r["seed"]) for r in out}
CFG = [("eventt", 1), ("lazy", 1), ("lazy", 2)]
for kind, R in CFG:
    for seed in range(SEEDS):
        if (kind, R, seed) in have:
            continue
        r = run(kind, R, seed)
        out.append(r)
        io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
        print("  %-7s R=%d seed%d  acc %.3f" % (kind, R, seed, r["acc"]), flush=True)

print("\n900 步，%d seeds：" % SEEDS)
for kind, R in CFG:
    rs = [r for r in out if r["kind"] == kind and r["R"] == R]
    if not rs:
        continue
    a = [r["acc"] for r in rs]
    print("  %-7s R=%d  %.3f ± %.3f  (n=%d)" % (kind, R, np.mean(a), np.std(a, ddof=1), len(a)))
print("INERTIA_OK")
