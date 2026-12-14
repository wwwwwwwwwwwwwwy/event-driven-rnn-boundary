"""mqar8 上 dense 崩溃是不是学习率造成的。

dense 在 §4ao 里用 lr=1e-4，eventc 用 5e-4。若 dense 换成 5e-4 也能学，
那「稀疏能学、稠密不能」就只是学习率没调好。
扫 dense 的 lr ∈ {1e-4, 5e-4, 1e-3, 2e-3}，H=1024，600 步，1 seed。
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
H, B, STEPS, EVAL_N = 1024, 64, 600, 120
task = tasks2.get("mqar8")
lossf = nn.CrossEntropyLoss()


def run(lr, seed=0):
    torch.manual_seed(seed)
    m, _ = models2.build("dense", task.n_in, H)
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
for lr in (1e-4, 5e-4, 1e-3, 2e-3):
    ms, acc = run(lr)
    rows.append({"arm": "dense", "lr": lr, "ms": round(ms, 2), "acc": round(acc, 4)})
    print("dense lr=%-7g  %7.2f ms  acc %.4f" % (lr, ms, acc), flush=True)

io.open("results/mqar8_dense_lr.json", "w", encoding="utf-8").write(json.dumps(
    {"task": "mqar8", "H": H, "steps": STEPS, "rows": rows}, indent=1, ensure_ascii=False))
print("\nLR_OK -> results/mqar8_dense_lr.json")
