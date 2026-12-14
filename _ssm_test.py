"""SSM 稀疏更新与低精度 hidden 的第一轮对照。

mqar4 与 mqar8，H=1024，600 步，1 seed。
注意 ssm 的参数只有 dense 的约 1/3（没有 W），所以参数数也一并报出来。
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
H, B, STEPS = 1024, 64, 600
EVAL_N = 120
lossf = nn.CrossEntropyLoss()
ARMS = (("dense", 1e-4), ("eventc@16", 5e-4), ("ssm@16", 5e-4), ("halfh", 5e-4))


def run(task, arm, lr, seed=0):
    torch.manual_seed(seed)
    m, _ = models2.build(arm, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    params = list(m.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(1234 + seed)
    for _ in range(5):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        opt.step()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    ms = (time.perf_counter() - t0) / STEPS * 1000
    m.eval()
    ok = tot = 0
    with torch.no_grad():
        for _ in range(EVAL_N):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    nparam = sum(p.numel() for p in m.parameters())
    return ms, ok / tot, nparam


rows = []
for tname in ("mqar4", "mqar8"):
    task = tasks2.get(tname)
    for arm, lr in ARMS:
        ms, acc, nparam = run(task, arm, lr)
        rows.append({"task": tname, "arm": arm, "ms": round(ms, 2), "acc": round(acc, 4),
                     "params": nparam})
        print("%-6s %-12s %8.2f ms  acc %.4f  params %d" % (tname, arm, ms, acc, nparam), flush=True)

io.open("results/ssm_test.json", "w", encoding="utf-8").write(json.dumps(
    {"H": H, "B": B, "steps": STEPS, "eval_n": EVAL_N, "rows": rows}, indent=1, ensure_ascii=False))
print("\nSSM_OK -> results/ssm_test.json")
