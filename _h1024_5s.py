import time, numpy as np, torch, torch.nn as nn, json
import models2, tasks2
torch.set_num_threads(6)
task = tasks2.get("mqar4")
def train(arch, lr, H, steps=900, seed=0):
    torch.manual_seed(seed)
    m,_ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters())+list(head.parameters()), lr=lr)
    lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(7+seed)
    t0=time.perf_counter(); curve=[]
    for step in range(1, steps+1):
        xb,yb = task.make_batch(64, rng)
        opt.zero_grad(set_to_none=True)
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        loss=lossf(lg[:,0], yb[:,0]); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(head.parameters()),1.0)
        opt.step()
        if step % 300 == 0:
            m.eval()
            with torch.no_grad():
                xe,ye=task.make_batch(256,np.random.default_rng(424242))
                oo=m(xe); acc=float((head(torch.stack([oo[t] for t in task.out_steps],1))[:,0].argmax(1)==ye[:,0]).float().mean())
            m.train(); curve.append(round(acc,3))
    ms=(time.perf_counter()-t0)/steps*1000
    ex=m.extra()
    return {"arch":arch,"H":H,"lr":lr,"seed":seed,"acc":curve[-1],"ms":round(ms,2),
            "union":round(ex.get("union_frac",1.0),4),"curve":curve}
print("H=1024, 5 seeds, 各自最优 lr  —— 交叉点验证")
res=[]
for seed in range(5):
    for arch,lr in (("dense",1e-4),("eventf@0.002",5e-4)):
        r=train(arch,lr,1024,seed=seed); res.append(r)
        print("  seed%d %-13s acc %.3f  并集 %5.1f%%  %6.2f ms/step" % (seed,arch,r["acc"],100*r["union"],r["ms"]), flush=True)
json.dump(res, open("results/h1024_5seed.json","w"), indent=1)
import numpy as np
for arch in ("dense","eventf@0.002"):
    rs=[r for r in res if r["arch"]==arch]
    a=np.array([r["acc"] for r in rs]); ms=np.array([r["ms"] for r in rs])
    print("%-13s acc %.3f±%.3f  ms %.1f±%.1f" % (arch,a.mean(),a.std(ddof=1),ms.mean(),ms.std(ddof=1)))
d=[r for r in res if r["arch"]=="dense"]; e=[r for r in res if r["arch"].startswith("event")]
da=np.array([r["acc"] for r in d]); ea=np.array([r["acc"] for r in e])
dd=da-ea
dm=np.array([r["ms"] for r in d]); em=np.array([r["ms"] for r in e])
print("配对 Δacc %.4f  (逐 seed: %s)" % (dd.mean(), " ".join("%+.3f"%x for x in dd)))
print("墙钟比 dense/event %.3f±%.3f" % ((dm/em).mean(), (dm/em).std(ddof=1)))
