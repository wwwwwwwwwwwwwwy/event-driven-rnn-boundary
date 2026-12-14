"""测内存带宽和 elementwise 算子，验证「带宽被 3D 应用抢占」这个假设。

如果 copy 带宽远低于理论值，而 matmul 正常，就能解释
「计算密集不慢、逐元素慢 8 倍」——也就是训练步慢而 matmul 微基准正常。
"""
import time
import numpy as np
import torch

torch.set_num_threads(10)
torch.set_flush_denormal(True)

# 1) 大块 copy 带宽（读 + 写）
n = 200_000_000  # 800 MB float32
a = torch.randn(n)
b = torch.empty_like(a)
for _ in range(5):
    b.copy_(a)
ts = []
for _ in range(25):
    t0 = time.perf_counter()
    b.copy_(a)
    ts.append(time.perf_counter() - t0)
med = float(np.median(ts))
print("copy 800 MB: p50 %6.1f ms  ->  带宽 %.1f GB/s（读+写）"
      % (med * 1000, 2 * n * 4 / (med * 1e9)))

# 2) elementwise：模拟 forward 里的小算子
x = torch.randn(64, 2048)
y = torch.randn(2048, 2048)
w = torch.randn(2048, 2048)
for _ in range(200):
    z = x * 2.0 + 1.0
ts = []
for _ in range(500):
    t0 = time.perf_counter()
    z = x * 2.0 + 1.0
    ts.append((time.perf_counter() - t0) * 1e6)
v = np.array(ts)
print("elementwise 64x2048: p50 %6.1f us  p95 %6.1f us  max %7.1f us  CV %5.1f%%"
      % (np.percentile(v, 50), np.percentile(v, 95), v.max(), 100 * v.std(ddof=1) / v.mean()))

# 3) 大矩阵逐元素（Adam 那类）
for _ in range(20):
    t = w * 1.0001
ts = []
for _ in range(60):
    t0 = time.perf_counter()
    t = w * 1.0001
    ts.append((time.perf_counter() - t0) * 1000)
v = np.array(ts)
print("elementwise 2048x2048 (16.8 MB): p50 %6.2f ms  p95 %6.2f ms  max %7.2f ms  -> %.1f GB/s"
      % (np.percentile(v, 50), np.percentile(v, 95), v.max(),
         2 * w.numel() * 4 / (np.percentile(v, 50) / 1000) / 1e9))

# 4) 同尺寸 matmul 做对照
for _ in range(20):
    x @ w
ts = []
for _ in range(100):
    t0 = time.perf_counter()
    x @ w
    ts.append((time.perf_counter() - t0) * 1000)
v = np.array(ts)
print("matmul 64x2048x2048: p50 %6.2f ms  p95 %6.2f ms  CV %5.1f%%"
      % (np.percentile(v, 50), np.percentile(v, 95), 100 * v.std(ddof=1) / v.mean()))
