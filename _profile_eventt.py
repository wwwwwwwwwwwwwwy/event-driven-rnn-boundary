"""用 profiler 数 eventt 一步里的算子，并归类：

- thr 组：aminmax / edges / bucketize / bincount / cumsum / gather / compare / mean / std / sigmoid
- 状态组：lam*u / W_in / h@W / tanh / h 更新 / u 清零
- 索引组：amax / nonzero / index_select

只数调用次数和相对占比，不报绝对时间（有 profiler 开销）。
"""
import os
import torch
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
torch.set_flush_denormal(True)

H = int(os.environ.get("H", "1024"))
B = 64
task = tasks2.get("mqar4")

torch.manual_seed(0)
m, _ = models2.build("eventt@0.002", task.n_in, H, record=False)
m.train()
import numpy as np
_rng = np.random.default_rng(1234)
xb, _ = task.make_batch(B, _rng)

# 先跑两步 warmup，让 profiler 只看到稳态
for _ in range(2):
    m(xb)

from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
    m(xb)

evts = [e for e in prof.key_averages() if e.self_cpu_time_total > 0]
evts.sort(key=lambda e: -e.count)
total = sum(e.count for e in evts)
print("H=%d  总算子调用 %d（含 backward 前的一次 forward，T=%d 步）"
      % (H, total, len(task.out_steps) and 120))
print()
print("%-42s %7s %8s" % ("op", "count", "self ms"))
for e in evts[:28]:
    print("%-42s %7d %8.2f" % (e.key[:42], e.count, e.self_cpu_time_total / 1000))

print()
print("按算子数量看：前 12 个算子占了 %.1f%%"
      % (100.0 * sum(e.count for e in evts[:12]) / total))
