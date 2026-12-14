"""缩放律：acc(H, K) 与 speed(H, K) 的形状。

固定 K=16（6.25% 更新率），扫 H ∈ {256,512,1024,2048,4096}，两个任务族。
H=512 留出，不参与拟合，用来验插值。
H=4096 的训练步数缩到 100（其余 600），单独标注。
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
K = 16
EVAL_N = 80
lossf = nn.CrossEntropyLoss()

CFG = []
for _task in ("mqar4", "copy8"):
    for _H in (256, 512, 1024, 2048, 4096):
        CFG.append((_task, _H, 100 if _H >= 4096 else 600))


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
for tname, H, steps in CFG:
    task = tasks2.get(tname)
    for arm, lr, seeds in (("dense", 1e-4, (0,)), ("eventc@%d" % K, 5e-4, (0, 1))):
        for seed in seeds:
            torch.manual_seed(seed)
            m, _ = models2.build(arm, task.n_in, H)
            head = nn.Linear(H, task.n_classes)
            params = list(m.parameters()) + list(head.parameters())
            opt = torch.optim.Adam(params, lr=lr)
            rng = np.random.default_rng(1234 + seed)
            t0 = time.perf_counter()
            for _ in range(steps):
                xb, yb = task.make_batch(B, rng)
                opt.zero_grad(set_to_none=True)
                o = m(xb)
                lg = head(torch.stack([o[t] for t in task.out_steps], 1))
                lossf(lg[:, 0], yb[:, 0]).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            secs = time.perf_counter() - t0
            acc = eval_acc(m, head, rng)
            rows.append({"task": tname, "H": H, "arm": arm, "seed": seed, "steps": steps,
                         "acc": round(acc, 4), "secs": round(secs, 2),
                         "ms_per_step": round(secs / steps * 1000, 2)})
            print("%-6s H=%-5d %-12s seed=%d steps=%d  acc %.4f  %.1fs (%.2f ms/step)"
                  % (tname, H, arm, seed, steps, acc, secs, secs / steps * 1000), flush=True)

io.open("results/scaling.json", "w", encoding="utf-8").write(
    json.dumps({"B": B, "K": K, "eval_n": EVAL_N, "rows": rows}, indent=1, ensure_ascii=False))
print("\nSCALING_OK -> results/scaling.json")
