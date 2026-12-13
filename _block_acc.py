import json, time, numpy as np, torch, torch.nn as nn
import models2, models3, tasks2
torch.set_num_threads(6)
task = tasks2.get("mqar4")
def train(arch, mod, lr, H=1024, steps=900, seed=0):
    torch.manual_seed(seed)
    m = mod.build(arch, task.n_in, H)
    if isinstance(m, tuple): m = m[0]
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
    ex = m.extra() if hasattr(m,"extra") else {}
    return {"arch":arch,"lr":lr,"seed":seed,"acc":curve[-1],"ms":round(ms,2),
            "union":round(float(ex.get("union_frac",1.0)),4)}
print("H=1024 精度：dense vs block8（3 seeds）")
out=[]
for seed in range(3):
    for arch,mod,lr in (("dense",models2,1e-4),("block@8",models3,1e-4)):
        r=train(arch,mod,lr,seed=seed); out.append(r)
        json.dump(out, open("results/block_h1024_acc.json","w"), indent=1)
        print("  seed%d %-8s acc %.3f  并集 %5.1f%%  %6.2f ms" % (seed,arch,r["acc"],100*r["union"],r["ms"]), flush=True)
for arch in ("dense","block@8"):
    rs=[r for r in out if r["arch"]==arch]
    a=np.array([r["acc"] for r in rs]); m_=np.array([r["ms"] for r in rs]); u=np.array([r["union"] for r in rs])
    print("%-8s acc %.3f±%.3f  并集 %.1f%%  %.1f±%.1f ms" % (arch,a.mean(),a.std(ddof=1),100*u.mean(),m_.mean(),m_.std(ddof=1)))
d=[r["acc"] for r in out if r["arch"]=="dense"]; b=[r["acc"] for r in out if r["arch"]=="block@8"]
print("配对 Δacc %.4f  逐 seed %s" % (np.mean(np.array(d)-np.array(b)), " ".join("%+.3f"%(x-y) for x,y in zip(d,b))))
