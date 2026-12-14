"""验证 8 倍差异是否来自 warmup：同一模型、同一批数据，warm 0 / 50 / 200 步后各测 30 步。"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2

torch.set_num_threads(10)
torch.set_flush_denormal(True)
H, B = 2048, 64
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()


def one_step(m, head, opt, xb, yb, params):
    opt.zero_grad(set_to_none=True)
    o = m(xb)
    lg = head(torch.stack([o[t] for t in task.out_steps], 1))
    loss = lossf(lg[:, 0], yb[:, 0])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()


torch.manual_seed(0)
m, _ = models2.build("dense", task.n_in, H)
head = nn.Linear(H, task.n_classes)
params = list(m.parameters()) + list(head.parameters())
opt = torch.optim.Adam(params, lr=1e-4)
rng = np.random.default_rng(1234)

print("task.out_steps 长度 = %d" % len(task.out_steps))
print("参数张量数 = %d" % len(params))

done = 0
for target in (0, 50, 200):
    while done < target:
        xb, yb = task.make_batch(B, rng)
        one_step(m, head, opt, xb, yb, params)
        done += 1
    ts = []
    for _ in range(30):
        xb, yb = task.make_batch(B, rng)
        t0 = time.perf_counter()
        one_step(m, head, opt, xb, yb, params)
        ts.append((time.perf_counter() - t0) * 1000)
    v = np.array(ts)
    print("warm %4d 后: p50 %7.2f  mean %7.2f  min %7.2f  max %7.2f  CV %5.1f%%"
          % (target, np.percentile(v, 50), v.mean(), v.min(), v.max(), 100 * v.std(ddof=1) / v.mean()))
