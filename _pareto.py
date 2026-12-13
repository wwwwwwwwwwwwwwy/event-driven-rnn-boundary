import time, numpy as np, torch, torch.nn as nn, json, os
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
            "union":round(ex.get("union_frac",1.0),4)}
CONFIGS = [("dense",1e-4)] + [("eventf@%g"%f, 5e-4) for f in (0.001,0.002,0.005,0.01)]
print("H=1024 帕累托前沿：acc vs 真实墙钟（5 seeds × %d 配置）" % len(CONFIGS))
print("%-14s %5s %8s %8s %8s" % ("arch","seed","acc","并集","ms"))
out=[]
for seed in range(5):
    for arch,lr in CONFIGS:
        r=train(arch,lr,1024,seed=seed); r["pareto"]=True; out.append(r)
        print("%-14s %5d %8.3f %7.1f%% %8.2f" % (arch,seed,r["acc"],100*r["union"],r["ms"]), flush=True)
        json.dump(out, open("results/pareto_h1024.json","w"), indent=1)
        os.path.exists("results/pareto_h1024.json") and None
print("\n=== 汇总（5 seeds）===")
for arch,_ in CONFIGS:
    rs=[r for r in out if r["arch"]==arch]
    a=np.array([r["acc"] for r in rs]); ms=np.array([r["ms"] for r in rs]); u=np.array([r["union"] for r in rs])
    print("%-14s acc %.3f±%.3f  并集 %.1f%%  %.1f±%.1f ms" % (arch,a.mean(),a.std(ddof=1),100*u.mean(),ms.mean(),ms.std(ddof=1)))
print("\nwrote results/pareto_h1024.json")
