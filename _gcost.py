import time, json, torch
torch.set_num_threads(6)
H,B = 1024,64
k = int(0.09*H)
W = torch.randn(H,H, requires_grad=True)
h = torch.randn(B,H)
idx = torch.arange(k)

def timeit(fn,n=20,warm=4):
    for _ in range(warm): fn()
    t0=time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter()-t0)/n*1000

# A: 稠密 matmul 的 fwd+bwd
def dense():
    W.grad=None
    y = h @ W.t()
    y.sum().backward()
# B: gather 后 matmul 的 fwd+bwd
def gather():
    W.grad=None
    Wk = W[:, idx]
    y = h @ Wk.t()
    y.sum().backward()

ta=timeit(dense); tb=timeit(gather)
print("H=%d k=%d  (并集 %.1f%%)" % (H,k,100*k/H))
print("  稠密 h@W.t()       fwd+bwd %.3f ms" % ta)
print("  gather 后 h@Wk.t() fwd+bwd %.3f ms   （慢 %.2f×）" % (tb, tb/ta))
print()
print("纯前向对比：")
def dense_f():
    with torch.no_grad(): return h @ W.t()
def gather_f():
    with torch.no_grad(): return h @ W[:,idx].t()
print("  稠密 %.3f ms    gather 后 %.3f ms" % (timeit(dense_f), timeit(gather_f)))
print()
print("梯度形状：")
W.grad=None; Wk=W[:,idx]; (h@Wk.t()).sum().backward()
print("  W.grad 形状 %s  元素数 %d（稠密），而实际只用到 %d 列" % (tuple(W.grad.shape), W.grad.numel(), k))
json.dump({"dense_fb":round(ta,4),"gather_fb":round(tb,4),"slowdown":round(tb/ta,3),
           "dense_f":round(timeit(dense_f),4),"gather_f":round(timeit(gather_f),4)},
          open("results/gather_cost.json","w"), indent=1)
print("wrote results/gather_cost.json")
