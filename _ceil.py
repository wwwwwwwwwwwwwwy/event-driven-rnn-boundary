import time, json, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(6)
task = tasks2.get("mqar4"); H=1024; B=64; T=task.seq_len
torch.manual_seed(0)
m,_ = models2.build("dense", task.n_in, H)
head = nn.Linear(H, task.n_classes)
opt = torch.optim.Adam(list(m.parameters())+list(head.parameters()), lr=1e-4)
lossf = nn.CrossEntropyLoss(); rng=np.random.default_rng(0)
xb,yb = task.make_batch(B, rng)

def full():
    opt.zero_grad(set_to_none=True)
    o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
    loss=lossf(lg[:,0], yb[:,0]); loss.backward(); opt.step()
def fwd_only():
    with torch.no_grad():
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        _=lossf(lg[:,0], yb[:,0])
def timeit(fn,n=12,warm=3):
    for _ in range(warm): fn()
    t0=time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter()-t0)/n*1000

tf=timeit(full); tfw=timeit(fwd_only)
tb=tf-tfw
print("H=1024 稠密：完整一步 %.2f ms   纯前向 %.2f ms   反向+优化器 %.2f ms" % (tf,tfw,tb))
print("反向占比 %.1f%%" % (100*tb/tf))
print()
print("=== 与实现无关的加速上限 ===")
print("事件臂的反向图与稠密**完全相同**（同样的 11 步、同样的参数），")
print("所以任何实现最多只能把「前向」那部分按并集比例缩小：")
for U in (0.09, 0.05, 0.02, 0.01):
    ideal = tb + tfw*U
    print("  并集 %4.1f%% → 事件理想耗时 %.2f ms → dense/event 上限 %.3f×"
          % (100*U, ideal, tf/ideal))
print()
print("即使并集降到 1%%、且前向开销为零，上限也只有 %.2f×。" % (tf/(tb+tfw*0.01)))
json.dump({"dense_full_ms":round(tf,2),"dense_forward_ms":round(tfw,2),
           "dense_backward_ms":round(tb,2),"backward_share":round(tb/tf,4),
           "ceilings":{str(U):round(tf/(tb+tfw*U),4) for U in (0.09,0.05,0.02,0.01)}},
          open("results/ceiling_impl_independent.json","w"), indent=1)
print("\nwrote results/ceiling_impl_independent.json")
