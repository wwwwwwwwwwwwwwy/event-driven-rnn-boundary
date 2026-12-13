import time, numpy as np, torch
import models2, tasks2
torch.set_num_threads(6)
def timeit(fn, n=30, warm=5):
    for _ in range(warm): fn()
    t0=time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter()-t0)/n*1000
H=512; B=64
W = torch.randn(H,H); u = torch.randn(B,H); h = torch.randn(B,H)
K = max(1,int(round(0.002*B*H)))
idx = torch.arange(int(0.1*H))
print("matmul(并集10%)   %6.3f ms" % timeit(lambda: h[:, idx] @ W[:, idx].t()))
print("gather W[:,idx]   %6.3f ms" % timeit(lambda: W[:, idx]))
print("top-K (B*H=%d)    %6.3f ms" % (B*H, timeit(lambda: u.abs().flatten().kthvalue(B*H-K+1))))
print("full sort         %6.3f ms" % timeit(lambda: u.abs().flatten().sort()))
print("sigmoid 软掩码    %6.3f ms" % timeit(lambda: torch.sigmoid((u.abs()-0.5)/0.1)))
print("flatten+abs       %6.3f ms" % timeit(lambda: u.abs().flatten()))
print()
print("按 11 个时间步折算（每步 = 上面所有项之和）")
tot = timeit(lambda: u.abs().flatten().kthvalue(B*H-K+1))*11 + timeit(lambda: (h[:, idx] @ W[:, idx].t()))*11 + timeit(lambda: torch.sigmoid((u.abs()-0.5)/0.1))*11
print("  估算下限 %.2f ms  vs 实测完整一步 29.27 ms" % tot)
