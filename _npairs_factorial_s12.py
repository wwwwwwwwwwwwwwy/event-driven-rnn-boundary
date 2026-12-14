"""§4be 中间带交互项的 3 seeds 复核：补跑 seeds 1,2（seed 0 已在 npairs_factorial.json）。

n_pairs ∈ {4, 6}，4 臂 dense/gru/eventc@16/sparsegru@16，H=1024，600 步。
把三 seed 的交互项合起来看均值、sd 和 t 值。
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
lossf = nn.CrossEntropyLoss()
ARMS = (("dense", 1e-4), ("gru", 3e-3), ("eventc@16", 5e-4), ("sparsegru@16", 3e-3))


def run(npairs, arm, lr, seed):
    task = MQAR(n_keys=32, n_vals=16, n_pairs=npairs, n_queries=2)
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


out = {"H": H, "steps": STEPS, "results": {}}
for npairs in (4, 6):
    for seed in (1, 2):
        res = {}
        for arm, lr in ARMS:
            acc = run(npairs, arm, lr, seed)
            res[arm] = round(acc, 4)
        inter = res["sparsegru@16"] - res["gru"] - res["eventc@16"] + res["dense"]
        out["results"]["%d_%d" % (npairs, seed)] = {"arms": res, "interaction": round(inter, 4)}
        print("n_pairs=%d seed=%d  dense %.4f gru %.4f eventc %.4f sparsegru %.4f  交互 %+.4f"
              % (npairs, seed, res["dense"], res["gru"], res["eventc@16"], res["sparsegru@16"], inter),
              flush=True)

io.open("results/npairs_factorial_seeds12.json", "w", encoding="utf-8").write(
    json.dumps(out, indent=1, ensure_ascii=False))
print("\nSEEDS12_OK -> results/npairs_factorial_seeds12.json")
