"""步数曲线：eventc 更准是不是「dense 过拟合 / 还没收敛」造成的假象。

同一段训练里每 200 步 eval 一次，看 acc 怎么动。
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
B = 64
H = int(os.environ.get("H", "1024"))
TOTAL = int(os.environ.get("TOTAL", "1000"))
EVERY = int(os.environ.get("EVERY", "200"))
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "0").split(","))
EVAL_N = int(os.environ.get("EVAL_N", "100"))
task = tasks2.get(os.environ.get("TASK", "mqar4"))
lossf = nn.CrossEntropyLoss()

ARMS = tuple((_a.split(":")[0], float(_a.split(":")[1]))
             for _a in os.environ.get("ARMS", "dense:1e-4,eventc@16:5e-4,eventt@0.002:5e-4").split(","))


def eval_acc(m, head, rng, n=EVAL_N):
    m.eval()
    ok = tot = 0
    with torch.no_grad():
        for _ in range(n):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    m.train()
    return ok / tot


rows = []
for arm, lr in ARMS:
    for seed in SEEDS:
        torch.manual_seed(seed)
        kw = {"record": True} if arm.startswith("eventt") else {}
        m, _ = models2.build(arm, task.n_in, H, **kw)
        head = nn.Linear(H, task.n_classes)
        params = list(m.parameters()) + list(head.parameters())
        opt = torch.optim.Adam(params, lr=lr)
        rng = np.random.default_rng(1234 + seed)
        curve = []
        t0 = time.perf_counter()
        for step in range(1, TOTAL + 1):
            xb, yb = task.make_batch(B, rng)
            opt.zero_grad(set_to_none=True)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            lossf(lg[:, 0], yb[:, 0]).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % EVERY == 0:
                curve.append((step, round(eval_acc(m, head, rng), 4)))
        secs = time.perf_counter() - t0
        rows.append({"arm": arm, "seed": seed, "curve": curve, "secs": round(secs, 1)})
        print("%-14s seed=%d  %s  %.1fs" % (arm, seed, " ".join("%d:%.4f" % (s, a) for s, a in curve), secs), flush=True)

io.open("results/steps_curve_%s_h%d.json" % (os.environ.get("TASK", "mqar4"), H), "w", encoding="utf-8").write(
    json.dumps({"H": H, "total": TOTAL, "every": EVERY, "seeds": list(SEEDS), "rows": rows},
               indent=1, ensure_ascii=False))
print("\nCURVE_OK")
