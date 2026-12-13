"""机器速度探针：固定的一段稠密计算，反复计时。

若它随时间变慢 → 机器层面（降频/抢占）；若它稳定 → 抖动来自被测进程自身。
"""
import os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
task = tasks2.get("mqar4")
torch.manual_seed(0)
m, _ = models2.build("dense", task.n_in, 1024)
lossf = nn.CrossEntropyLoss()
x = task.make_batch(64, np.random.default_rng(0))[0]
y = task.make_batch(64, np.random.default_rng(1))[1]
head = nn.Linear(1024, task.n_classes)
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=1e-4)

def probe(n=30):
    t0 = time.perf_counter()
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        o = m(x)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], y[:, 0]).backward()
        opt.step()
    return (time.perf_counter() - t0) / n * 1000

print("%8s %10s" % ("秒", "固定基准 ms"))
base = None
for i in range(18):
    ms = probe()
    if base is None:
        base = ms
    print("%8d %10.2f   (%+.1f%%)" % (i * 20, ms, 100 * (ms / base - 1)), flush=True)
    time.sleep(20)
print("CALIB_OK")
