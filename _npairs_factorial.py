"""在中间带配置（n_pairs=4 和 6）上跑 2×2 析因：dense / gru / eventc@16 / sparsegru@16。

前几轮的析因是在 dense 崩掉的 mqar8/mqar16（0.066~0.069）或饱和的 copy 上做的，
交互项都不可比。这里选 dense 落在 0.1~0.9 的 n_pairs=4、6，H=1024，600 步。
交互项 = acc(sparsegru) - acc(gru) - acc(eventc) + acc(dense)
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


def run(npairs, arm, lr, seed=0):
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
    return ms, ok / tot, sum(p.numel() for p in m.parameters())


out = {"H": H, "steps": STEPS, "results": {}}
for npairs in (4, 6):
    res = {}
    for arm, lr in ARMS:
        ms, acc, npar = run(npairs, arm, lr)
        res[arm] = {"ms": round(ms, 2), "acc": round(acc, 4), "params": npar}
        print("n_pairs=%d %-16s %8.2f ms  acc %.4f  params %d" % (npairs, arm, ms, acc, npar), flush=True)
    inter = res["sparsegru@16"]["acc"] - res["gru"]["acc"] - res["eventc@16"]["acc"] + res["dense"]["acc"]
    out["results"][str(npairs)] = {"arms": res, "interaction": round(inter, 4),
                                   "dense_in_band": bool(0.1 < res["dense"]["acc"] < 0.9)}
    print("n_pairs=%d 交互项 = %+.4f   (mqar8 -0.163~-0.182, mqar16 -0.122)" % (npairs, inter), flush=True)

io.open("results/npairs_factorial.json", "w", encoding="utf-8").write(
    json.dumps(out, indent=1, ensure_ascii=False))
print("\nNPFAC_OK -> results/npairs_factorial.json")
