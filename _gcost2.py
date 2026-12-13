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

def dense():                      # u += h @ W.t()
    W.grad=None
    y = h @ W.t(); y.sum().backward()
def gather():                     # u += h[:,idx] @ W[:,idx].t()
    W.grad=None
    y = h[:,idx] @ W[:,idx].t(); y.sum().backward()

ta=timeit(dense); tb=timeit(gather)
print("H=%d k=%d（并集 %.1f%%）" % (H,k,100*k/H))
print("  稠密   h@W.t()            fwd+bwd %.3f ms" % ta)
print("  gather h[:,idx]@W[:,idx].t fwd+bwd %.3f ms  （%.2f×）" % (tb, tb/ta))
def dense_f():
    with torch.no_grad(): return h @ W.t()
def gather_f():
    with torch.no_grad(): return h[:,idx] @ W[:,idx].t()
tf, tg = timeit(dense_f), timeit(gather_f)
print("  纯前向：稠密 %.3f ms   gather %.3f ms （%.2f×）" % (tf, tg, tg/tf))
print()
W.grad=None; y=h[:,idx] @ W[:,idx].t(); y.sum().backward()
print("  W.grad 形状 %s，元素 %d；实际只用到 %d 列（%.1f%%）"
      % (tuple(W.grad.shape), W.grad.numel(), k, 100*k/H))
print("  → autograd 每步都在分配并累加一个完整 H×H 梯度，即使只有 %.0f%% 的列有非零。" % (100*k/H))
json.dump({"H":H,"k":k,"dense_fb":round(ta,4),"gather_fb":round(tb,4),
           "slowdown_fb":round(tb/ta,3),"dense_f":round(tf,4),"gather_f":round(tg,4),
           "fwd_ratio":round(tg/tf,3), "grad_numel":int(W.grad.numel()), "used_cols":k},
          open("results/gather_cost.json","w"), indent=1)
print("wrote results/gather_cost.json")
