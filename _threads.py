"""验证尾部停顿是否来自 OpenMP 线程唤醒：同一批算子，换线程数看 p50/p95。

若 p95 随线程数下降，说明是 fork-join 唤醒延迟；若 p95 与线程数无关，说明是外部中断。
"""
import io
import json
import time
import numpy as np
import torch

torch.set_flush_denormal(True)
x = torch.randn(64, 2048)
w = torch.randn(2048, 2048)

rows = []
print("%-8s | %-28s | %-28s" % ("threads", "elementwise 64x2048 (us)", "matmul 64x2048x2048 (ms)"))
print("%-8s | %8s %8s %8s | %8s %8s %8s" % ("", "p50", "p95", "max", "p50", "p95", "max"))
for nt in (1, 2, 4, 10, 16):
    torch.set_num_threads(nt)
    for _ in range(300):
        z = x * 2.0 + 1.0
    ts = []
    for _ in range(600):
        t0 = time.perf_counter()
        z = x * 2.0 + 1.0
        ts.append((time.perf_counter() - t0) * 1e6)
    v = np.array(ts)

    for _ in range(50):
        y = x @ w
    tm = []
    for _ in range(200):
        t0 = time.perf_counter()
        y = x @ w
        tm.append((time.perf_counter() - t0) * 1000)
    m = np.array(tm)

    rows.append({"threads": nt,
                 "ew_p50_us": round(float(np.percentile(v, 50)), 1),
                 "ew_p95_us": round(float(np.percentile(v, 95)), 1),
                 "ew_max_us": round(float(v.max()), 1),
                 "mm_p50_ms": round(float(np.percentile(m, 50)), 3),
                 "mm_p95_ms": round(float(np.percentile(m, 95)), 3),
                 "mm_max_ms": round(float(m.max()), 3)})
    print("%-8d | %8.1f %8.1f %8.1f | %8.3f %8.3f %8.3f"
          % (nt, np.percentile(v, 50), np.percentile(v, 95), v.max(),
             np.percentile(m, 50), np.percentile(m, 95), m.max()))


io.open("results/threads_scaling.json", "w", encoding="utf-8").write(json.dumps(
    {"H": 2048, "batch": 64, "elementwise_shape": [64, 2048],
     "matmul": "64x2048 @ 2048x2048", "rows": rows}, indent=1, ensure_ascii=False))
print("\nTHREADS_OK -> results/threads_scaling.json")
