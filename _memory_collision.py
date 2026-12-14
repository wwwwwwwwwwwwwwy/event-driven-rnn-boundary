"""把 memory collisions 变成可测的定量：扫「每步新写入比例」与召回精度的关系。

两个家族各有自己的「新写入比例」：
- eventc@K：每步改写 1/K 的维度 -> write_frac = 1/K
- SparseSSM(decay=A)：h_t = A*h_{t-1} + B*x_t -> 每步新信息占比 ≈ 1-A

统一用 write_frac，看 acc(write_frac) 是不是一条跨家族重合的曲线，并找临界值。
H=1024，mqar4 与 mqar8，300 步，1 seed。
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
H, B, STEPS, EVAL_N = 1024, 64, 300, 120
lossf = nn.CrossEntropyLoss()


def run(task, m, lr, seed=0):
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
for tname in ("mqar4", "mqar8"):
    task = tasks2.get(tname)
    torch.manual_seed(0)
    m, _ = models2.build("dense", task.n_in, H)
    ms, acc = run(task, m, 1e-4)
    rows.append({"task": tname, "family": "dense", "param": "dense", "write_frac": 1.0,
                 "ms": round(ms, 2), "acc": round(acc, 4)})
    print("%-6s dense       write 1.000  %7.2f ms  acc %.4f" % (tname, ms, acc), flush=True)

    for K in (8, 16, 32, 64):
        torch.manual_seed(0)
        m, _ = models2.build("eventc@%d" % K, task.n_in, H)
        ms, acc = run(task, m, 5e-4)
        rows.append({"task": tname, "family": "eventc", "param": "K=%d" % K,
                     "write_frac": round(1.0 / K, 4), "ms": round(ms, 2), "acc": round(acc, 4)})
        print("%-6s eventc@%-3d write %.4f  %7.2f ms  acc %.4f"
              % (tname, K, 1.0 / K, ms, acc), flush=True)

    for A in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        torch.manual_seed(0)
        m = models2.SparseSSM(task.n_in, H, K=16, decay=A)
        ms, acc = run(task, m, 5e-4)
        rows.append({"task": tname, "family": "ssm", "param": "A=%g" % A,
                     "write_frac": round(1.0 - A, 4), "ms": round(ms, 2), "acc": round(acc, 4)})
        print("%-6s ssm A=%-5g write %.4f  %7.2f ms  acc %.4f"
              % (tname, A, 1.0 - A, ms, acc), flush=True)

io.open("results/memory_collision_thresh.json", "w", encoding="utf-8").write(json.dumps(
    {"H": H, "B": B, "steps": STEPS, "eval_n": EVAL_N, "rows": rows},
    indent=1, ensure_ascii=False))
print("\nCOLLISION_OK -> results/memory_collision.json")
