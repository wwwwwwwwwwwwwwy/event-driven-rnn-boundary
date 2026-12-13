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
out=json.load(open("results/block_h1024_acc.json"))
have={(r["arch"],r["seed"]) for r in out}
print("补齐到 8 seeds（已有 %d 个 run）" % len(out))
for seed in range(8):
    for arch,mod,lr in (("dense",models2,1e-4),("block@8",models3,1e-4)):
        if (arch,seed) in have: continue
        r=train(arch,mod,lr,seed=seed); out.append(r); have.add((arch,seed))
        json.dump(out, open("results/block_h1024_acc.json","w"), indent=1)
        print("  seed%d %-8s acc %.3f  并集 %5.1f%%  %6.2f ms" % (seed,arch,r["acc"],100*r["union"],r["ms"]), flush=True)
print()
d=[r for r in out if r["arch"]=="dense"]; b=[r for r in out if r["arch"].startswith("block")]
seeds=sorted(set(r["seed"] for r in d) & set(r["seed"] for r in b))
da=np.array([next(r["acc"] for r in d if r["seed"]==s) for s in seeds])
ba=np.array([next(r["acc"] for r in b if r["seed"]==s) for s in seeds])
diff=da-ba
rng=np.random.default_rng(0)
bs=[diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(10000)]
lo,hi=np.percentile(bs,[2.5,97.5])
print("n=%d  dense %.4f±%.4f  block8 %.4f±%.4f" % (len(seeds),da.mean(),da.std(ddof=1),ba.mean(),ba.std(ddof=1)))
print("配对 Δacc(dense-block) = %+.4f  95%% CI [%+.4f, %+.4f]  %s"
      % (diff.mean(), lo, hi, "CI 跨 0（不可区分）" if lo<=0<=hi else "显著"))
json.dump({"runs":out,"paired":{"n":int(len(seeds)),"dense_mean":round(float(da.mean()),4),
          "block_mean":round(float(ba.mean()),4),"diff":round(float(diff.mean()),4),
          "ci95":[round(float(lo),4),round(float(hi),4)],"ci_crosses_0":bool(lo<=0<=hi)}},
          open("results/block_h1024_summary.json","w"), indent=1)
print("wrote results/block_h1024_summary.json")
