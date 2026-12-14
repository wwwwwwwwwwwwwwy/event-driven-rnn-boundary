"""固定 H=1024，只改 density（K=4/8/16/32/64），看 ratio 怎么走。

这是 Amdahl 分解的可测替代：固定 H 时 T_mm 与 T_fix 都固定，
唯一变化的是 matmul 的归约维 H/K。若 ratio 只由 density 决定，
它应当按 1/(1-density) 饱和；若继续涨，说明还有别的因素。
"""
import io
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2

torch.set_flush_denormal(True)
torch.set_num_threads(10)
B, H = 64, 1024
STEPS = 600
SEEDS = (0, 1)
task = tasks2.get(os.environ.get("TASK", "mqar4"))
lossf = nn.CrossEntropyLoss()


def run(arm, lr, seed):
    torch.manual_seed(seed)
    m, _ = models2.build(arm, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    params = list(m.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(1234 + seed)
    t0 = time.perf_counter()
    for _ in range(STEPS):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    secs = time.perf_counter() - t0
    m.eval()
    ok = tot = 0
    with torch.no_grad():
        for _ in range(80):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    return secs / STEPS * 1000, ok / tot


dvals = [run("dense", 1e-4, 0)[0]]
rows = []
for K in (4, 8, 16, 32, 64):
    vals = [run("eventc@%d" % K, 5e-4, s) for s in SEEDS]
    ms = float(np.mean([v[0] for v in vals]))
    acc = float(np.mean([v[1] for v in vals]))
    dref = float(np.mean(dvals))
    rows.append({"K": K, "density": 1.0 / K, "dense_ms": round(dref, 2),
                 "event_ms": round(ms, 2), "ratio": round(dref / ms, 3),
                 "acc": round(acc, 4)})
    print("K=%-3d density=%.3f  dense %.1f  event %.1f  ratio %.3f  acc %.4f"
          % (K, 1.0 / K, dref, ms, dref / ms, acc), flush=True)

io.open("results/density_sweep.json", "w", encoding="utf-8").write(
    json.dumps({"H": H, "task": os.environ.get("TASK", "mqar4"), "steps": STEPS,
                "seeds": list(SEEDS), "rows": rows}, indent=1, ensure_ascii=False))
print("\nDENSITY_OK -> results/density_sweep.json")
