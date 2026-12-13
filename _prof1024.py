import time, torch, numpy as np
torch.set_num_threads(6)
def timeit(fn, n=40, warm=8):
    for _ in range(warm): fn()
    t0=time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter()-t0)/n*1000
print("H=1024, B=64, 11 个时间步的总开销拆解")
B,H,T=64,1024,11
u=torch.randn(B,H); W=torch.randn(H,H); h=torch.randn(B,H)
K=max(1,int(round(0.002*B*H))); idx=torch.arange(int(0.09*H))
r_sort=timeit(lambda: u.abs().flatten().kthvalue(B*H-K+1))
r_mm  =timeit(lambda: h[:,idx]@W[:,idx].t())
r_g   =timeit(lambda: W[:,idx])
r_sig =timeit(lambda: torch.sigmoid((u.abs()-0.5)/0.1))
r_where=timeit(lambda: torch.where(u.abs()>=0.5, torch.tanh(u), h*0.9))
print("  单次 top-K        %6.3f ms  ×11 = %5.2f ms" % (r_sort, r_sort*11))
print("  单次 matmul(9%%)   %6.3f ms  ×11 = %5.2f ms" % (r_mm, r_mm*11))
print("  单次 gather       %6.3f ms  ×11 = %5.2f ms" % (r_g, r_g*11))
print("  单次 sigmoid      %6.3f ms  ×11 = %5.2f ms" % (r_sig, r_sig*11))
print("  单次 where+tanh   %6.3f ms  ×11 = %5.2f ms" % (r_where, r_where*11))
tot=(r_sort+r_mm+r_g+r_where)*11
print("  ---- 合计 %.2f ms/step（对照：ABBA 实测 event 77.12、dense 62.41）" % tot)
print("\n若把 top-K 摊到每 10 步一次：top-K 从 %.2f 降到 %.2f ms，"
      "预计单步节省 %.2f ms" % (r_sort*11, r_sort*11/10, r_sort*11*0.9))
