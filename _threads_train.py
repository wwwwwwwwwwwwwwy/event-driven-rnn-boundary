"""在真实训练步上验证线程数影响：dense vs eventt，threads = 2/4/10。

每个组合测 3 轮 × 30 步，报每轮均值的中位数——避免单轮被尾巴拖死。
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
H = int(os.environ.get("H", "2048"))
B, STEPS, ROUNDS = 64, 30, 3
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()


def build(arm, lr, seed=0):
    torch.manual_seed(seed)
    kw = {"record": True} if arm.startswith("eventt") else {}
    m, _ = models2.build(arm, task.n_in, H, **kw)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    return m, head, opt


def run(m, head, opt, rng, steps):
    params = list(m.parameters()) + list(head.parameters())
    t0 = time.perf_counter()
    for _ in range(steps):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return (time.perf_counter() - t0) / steps * 1000


trows = []
print("H=%d  batch=%d  steps/round=%d  rounds=%d" % (H, B, STEPS, ROUNDS))
print("%-6s %-18s %10s %10s %10s" % ("thr", "arm", "p50 ms", "min ms", "union"))
for nt in (2, 4, 10):
    torch.set_num_threads(nt)
    for arm, lr in (("dense", 1e-4), ("eventt@0.002", 5e-4)):
        torch.manual_seed(0)
        m, head, opt = build(arm, lr)
        rng = np.random.default_rng(1234)
        for _ in range(20):
            run(m, head, opt, rng, 5)
        vals = [run(m, head, opt, rng, STEPS) for _ in range(ROUNDS)]
        ex = m.extra()
        trows.append({"threads": nt, "arm": arm,
                      "p50": round(float(np.median(vals)), 2),
                      "min": round(float(min(vals)), 2),
                      "max": round(float(max(vals)), 2),
                      "union": round(ex["union_frac"], 5) if getattr(m, "record", False) else None})
        print("%-6d %-18s %10.2f %10.2f %10s"
              % (nt, arm, np.median(vals), min(vals),
                 ("%.2f%%" % (100 * ex["union_frac"])) if getattr(m, "record", False) else "n/a"), flush=True)


io.open("results/threads_train_h%d.json" % H, "w", encoding="utf-8").write(json.dumps(
    {"H": H, "batch": B, "steps_per_round": STEPS, "rounds": ROUNDS, "rows": trows},
    indent=1, ensure_ascii=False))
print("\nTHREADS_TRAIN_OK -> results/threads_train_h%d.json" % H)
