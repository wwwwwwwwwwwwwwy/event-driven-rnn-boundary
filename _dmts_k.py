"""第三个任务族 dmts：K 效应是否仍然比 batch 弱一个量级。

dmts 是延迟匹配样本（二分类，T=16，out_steps=[15]），与 mqar4（多查询、16 类）
和 copy8（复制 8 个符号）在结构上都不同。

H=1024，K ∈ {16, 64}，与 dense 对比 ms/step 与 acc。
"""
import io
import json
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2

torch.set_flush_denormal(True)
torch.set_num_threads(10)
H, B = 1024, 64
STEPS = 600
EVAL_N = 150
import os
task = tasks2.get(os.environ.get("TASK", "dmts"))
lossf = nn.CrossEntropyLoss()
ARMS = (("dense", 1e-4), ("eventc@16", 5e-4), ("eventc@64", 5e-4))


def run(arm, lr, seed):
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
    return ms, ok / tot


rows = []
for arm, lr in ARMS:
    vals = [run(arm, lr, s) for s in (0, 1, 2)]
    ms = float(np.median([v[0] for v in vals]))
    acc = float(np.mean([v[1] for v in vals]))
    accs = [round(v[1], 4) for v in vals]
    rows.append({"arm": arm, "ms": round(ms, 2), "acc": round(acc, 4), "accs": accs})
    print("%-12s %8.2f ms  acc %.4f (三个 seed: %s)" % (arm, ms, acc, accs), flush=True)

d = rows[0]["ms"]
print()
for r in rows[1:]:
    print("%-12s ratio %.3f   acc 差 %+.4f" % (r["arm"], d / r["ms"], r["acc"] - rows[0]["acc"]))
print()
print("K 的倍率（K=64 / K=16）= %.3f" % (rows[1]["ms"] / rows[2]["ms"]))

io.open("results/%s_k.json" % os.environ.get("TASK", "dmts"), "w", encoding="utf-8").write(json.dumps(
    {"task": os.environ.get("TASK", "dmts"), "H": H, "B": B, "steps": STEPS, "eval_n": EVAL_N, "rows": rows},
    indent=1, ensure_ascii=False))
print("\nDMTS_OK -> results/dmts_k.json")
