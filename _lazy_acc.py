"""惰性激活的精度代价：R=1/2/4/8，H=1024，300 步，3 seeds。

判据：R=4 时 acc 掉 <0.02 算可用；R=8 多半会崩。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, models_lazy, tasks2

H, STEPS, LR, BATCH = 1024, 300, 5e-4, 64
SEEDS = int(os.environ.get("SEEDS", "3"))
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
torch.set_flush_denormal(True)
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
PATH = "results/lazy_acc.json"


def train(R, seed):
    torch.manual_seed(seed)
    m = models_lazy.EventLazyRNN(task.n_in, H, R=R)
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
    return {"R": R, "seed": seed, "acc": round(acc, 4)}


out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
have = {(r["R"], r["seed"]) for r in out}
for R in (1, 2, 4, 8):
    for seed in range(SEEDS):
        if (R, seed) in have:
            continue
        r = train(R, seed)
        out.append(r)
        io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
        print("  R=%d seed%d  acc %.3f" % (R, seed, r["acc"]), flush=True)

print("\n对照：稠密 0.312 / eventt 0.284（同为 300 步口径时会更低）")
print("%-4s %-10s %-8s" % ("R", "acc", "相对 R=1"))
base = None
for R in (1, 2, 4, 8):
    rs = [r for r in out if r["R"] == R]
    if not rs:
        continue
    a = np.mean([r["acc"] for r in rs])
    if base is None:
        base = a
    print("%-4d %.3f±%.3f  %+.3f" % (R, a, np.std([r["acc"] for r in rs], ddof=1), a - base))
print("LAZY_ACC_OK")
