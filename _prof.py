import time, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(6)
task = tasks2.get("mqar4")

def timeit(fn, n=30, warm=5):
    for _ in range(warm): fn()
    t0=time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter()-t0)/n*1000

H=512; B=64
m,_ = models2.build("event@0.002", task.n_in, H)
head = nn.Linear(H, task.n_classes)
x,y = task.make_batch(B, np.random.default_rng(0))
lossf = nn.CrossEntropyLoss()

def full_step():
    o=m(x); lg=head(torch.stack([o[t] for t in task.out_steps],1))
    loss=lossf(lg[:,0], y[:,0]); loss.backward()
    m.zero_grad(); head.zero_grad()

print("=== H=%d B=%d 完整一步 %.2f ms ===" % (H, B, timeit(full_step)))

# 分段计时
W = m.W.detach(); u = torch.randn(B,H); h = torch.randn(B,H)
K = max(1,int(round(0.002*B*H)))
def t_matmul():
    idx = torch.arange(int(0.1*H))
    _ = h[:, idx] @ W[:, idx].t()
def t_topk():
    s=u.abs().flatten(); _=s.kthvalue(s.numel()-K+1)
def t_sigmoid():
    _ = torch.sigmoid((u.abs()-0.5)/0.1)
def t_gather():
    idx = torch.arange(int(0.1*H)); _ = W[:, idx]
print("  纯 matmul(并集10%%)      %6.3f ms" % timeit(t_matmul))
print("  纯 gather W[:,idx]       %6.3f ms" % timeit(t_gather))
print("  纯 top-K (B*H=%d)        %6.3f ms" % timeit(t_topk) + "  <-- B*H=%d" % (B*H))
print("  纯 sigmoid 软掩码        %6.3f ms" % timeit(t_sigmoid))
print("  （以上 × 11 个时间步 = 每步总开销的下限）")
