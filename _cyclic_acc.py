"""静态轮转到底还能不能学：dense / eventc@8 / eventc@16 / eventc@32 / eventt。

三者并集分别是 12.5% / 6.25% / 3.1% / ~6%，eventc@16 与 eventt 同量级。
每配置 600 步 × 3 seeds，eval 200 批。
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
H_LIST = tuple(int(x) for x in os.environ.get("H_LIST", "2048").split(","))
STEPS = int(os.environ.get("STEPS", "600"))
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "0,1,2").split(","))
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()

ARMS = (("dense", 1e-4), ("eventc@8", 5e-4), ("eventc@16", 5e-4),
        ("eventc@32", 5e-4), ("eventt@0.002", 5e-4))


def eval_acc(m, head, rng, n=int(os.environ.get("EVAL_N", "50"))):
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
for H in H_LIST:
    for arm, lr in ARMS:
        accs = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            kw = {"record": True} if arm.startswith("eventt") else {}
            m, _ = models2.build(arm, task.n_in, H, **kw)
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
            acc = eval_acc(m, head, rng)
            accs.append(acc)
            ex = m.extra() if hasattr(m, "extra") else {}
            print("H=%d %-14s seed=%d  acc %.4f  union %s  %.1fs"
                  % (H, arm, seed, acc,
                     ("%.3f" % ex["union_frac"]) if ex.get("union_frac") is not None else "-",
                     secs), flush=True)
        rows.append({"H": H, "arm": arm, "accs": [round(a, 4) for a in accs],
                     "mean": round(float(np.mean(accs)), 4),
                     "sd": round(float(np.std(accs, ddof=1)), 4)})
        print("  -> %-14s mean %.4f +- %.4f" % (arm, np.mean(accs), np.std(accs, ddof=1)), flush=True)

io.open("results/cyclic_acc_h%d.json" % H_LIST[0], "w", encoding="utf-8").write(
    json.dumps({"H": H_LIST[0], "steps": STEPS, "seeds": list(SEEDS), "rows": rows},
               indent=1, ensure_ascii=False))
print("\nCYCLIC_ACC_OK -> results/cyclic_acc_h2048.json")
