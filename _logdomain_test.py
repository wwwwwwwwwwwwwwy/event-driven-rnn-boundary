"""新机制检验：对数域 hidden 状态 vs 非稀疏 SSM vs dense vs eventc。

- logrnn: 状态以 log 空间存储（h=lam*h+softplus(Wx)，logaddexp 递推）
- ssm@1: 非稀疏 SSM（K=1，每步全量更新；相当于标准对角 SSM）
两个都按指令「换一个未被覆盖的机制」。

mqar4 与 mqar8，H=1024，600 步，1 seed，lr=5e-4（logrnn/事件臂）、1e-4（dense）。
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
lossf = nn.CrossEntropyLoss()
ARMS = (("dense", 1e-4), ("eventc@16", 5e-4), ("ssm@1", 5e-4), ("logrnn", 5e-4))


def run(task, arm, lr, seed=0):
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


rows = []
for tname in ("mqar4", "mqar8"):
    task = tasks2.get(tname)
    for arm, lr in ARMS:
        ms, acc, npar = run(task, arm, lr)
        rows.append({"task": tname, "arm": arm, "ms": round(ms, 2), "acc": round(acc, 4),
                     "params": npar})
        print("%-6s %-10s %8.2f ms  acc %.4f  params %d" % (tname, arm, ms, acc, npar), flush=True)

io.open("results/logdomain_test.json", "w", encoding="utf-8").write(json.dumps(
    {"H": H, "steps": STEPS, "rows": rows}, indent=1, ensure_ascii=False))
print("\nLOGDOMAIN_OK -> results/logdomain_test.json")
