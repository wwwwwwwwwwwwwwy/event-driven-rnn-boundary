"""在更难的 MQAR（n_pairs=16，T=35）上把 dense 拉起来。

上一轮 dense 是 0.0665（tanh, lr=1e-4）。这里试 tanh 大 lr 与 ReLU-Elman，
目标：找到能落在 0.1~0.9 的「活 dense」，才有资格重算交互项。
"""
import io
import json
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2
from tasks2 import MQAR

torch.set_flush_denormal(True)
torch.set_num_threads(10)
H, B, STEPS, EVAL_N = 1024, 64, 600, 120
task = MQAR(n_keys=32, n_vals=16, n_pairs=16, n_queries=2)
lossf = nn.CrossEntropyLoss()
CASES = (("dense", 1e-3), ("dense", 1e-2), ("relu", 1e-3), ("relu", 1e-2), ("relu", 3e-2))


def run(arm, lr, seed=0):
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
    for _ in range(STEPS):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    m.eval()
    ok = tot = 0
    with torch.no_grad():
        for _ in range(EVAL_N):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    return ok / tot


rows = []
for arm, lr in CASES:
    acc = run(arm, lr)
    rows.append({"arm": arm, "lr": lr, "acc": round(acc, 4)})
    print("%-8s lr=%-7g  acc %.4f  %s" % (arm, lr, acc,
          "OK(0.1~0.9)" if 0.1 < acc < 0.9 else "not in band"), flush=True)

best = max(rows, key=lambda x: x["acc"])
print()
print("最好配置: %s lr=%g acc %.4f" % (best["arm"], best["lr"], best["acc"]))
io.open("results/mqar16_dense.json", "w", encoding="utf-8").write(json.dumps(
    {"task": "mqar_npairs16", "H": H, "steps": STEPS, "rows": rows, "best": best},
    indent=1, ensure_ascii=False))
print("\nMQ16DENSE_OK -> results/mqar16_dense.json")
