"""区分「偶发停顿」和「持续降速」：同一次 H=2048 matmul 跑 300 次，看耗时分布。

- 若 p50 正常、p99 暴涨  -> 偶发停顿（宿主抢占 / 中断），中位数可用
- 若 p50 本身就是 3.5 倍 -> 持续降速（降频 / 缓存 / 内存带宽），中位数也不可用
"""
import os
import time
import numpy as np
import torch

torch.set_num_threads(10)
torch.set_flush_denormal(True)

for H in (1024, 2048, 4096):
    a = torch.randn(64, H)
    b = torch.randn(H, H)
    # warmup
    for _ in range(30):
        a @ b
    ts = []
    for _ in range(300):
        t0 = time.perf_counter()
        a @ b
        ts.append((time.perf_counter() - t0) * 1000)
    v = np.array(ts)
    print("H=%-5d p50 %7.3f  p90 %7.3f  p95 %7.3f  p99 %7.3f  max %8.3f  mean %7.3f  CV %5.1f%%"
          % (H, np.percentile(v, 50), np.percentile(v, 90), np.percentile(v, 95),
             np.percentile(v, 99), v.max(), v.mean(), 100 * v.std(ddof=1) / v.mean()))
    slow = v > 5 * np.percentile(v, 50)
    print("        超过 5x p50 的次数: %d / %d" % (int(slow.sum()), len(v)))

# 同时看 16K x 16K 的纯大矩阵乘（缓存压力更大）
a = torch.randn(1024, 1024)
b = torch.randn(1024, 1024)
for _ in range(10):
    a @ b
ts = []
for _ in range(100):
    t0 = time.perf_counter()
    a @ b
    ts.append((time.perf_counter() - t0) * 1000)
v = np.array(ts)
print("\n1024x1024 square  p50 %7.3f  p95 %7.3f  max %8.3f  CV %5.1f%%"
      % (np.percentile(v, 50), np.percentile(v, 95), v.max(), 100 * v.std(ddof=1) / v.mean()))
