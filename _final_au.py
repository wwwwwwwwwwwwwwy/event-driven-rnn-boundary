"""最终干净对照：eventx vs eventb(λ=0) vs eventb(λ=1)，完全相同的训练脚本（含裁剪）。"""
import io, json, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(6)
H, STEPS, LR, CLIP = 1024, 900, 5e-4, 1.0
task = tasks2.get("mqar4")
def train(arch, lam, seed):
    torch.manual_seed(seed)
    m,_ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters())+list(head.parameters()), lr=LR)
    lossf=nn.CrossEntropyLoss(); rng=np.random.default_rng(7+seed)
    for step in range(1, STEPS+1):
        xb,yb=task.make_batch(64,rng)
        opt.zero_grad(set_to_none=True)
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        loss=lossf(lg[:,0],yb[:,0])
        if lam>0 and getattr(m,"soft_rate",None) is not None:
            sr=m.soft_rate; loss=loss+lam*((sr-sr.mean())**2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(head.parameters()), CLIP)
        opt.step()
    m.eval()
    with torch.no_grad():
        xe,ye=task.make_batch(256,np.random.default_rng(424242))
        oo=m(xe); acc=float((head(torch.stack([oo[t] for t in task.out_steps],1))[:,0].argmax(1)==ye[:,0]).float().mean())
    ex=m.extra()
    return {"arch":arch,"lam":lam,"seed":seed,"acc":round(acc,4),"union":round(float(ex["union_frac"]),4)}
CFG=[("eventx@0.002",0.0),("eventb@0.002",0.0),("eventb@0.002",1.0)]
print("同一训练脚本（clip=1.0），3 seeds。对照 dense 0.312@100%")
print("%-14s %4s %5s %8s %9s" % ("arch","lam","seed","acc","并集"))
out=[]
for arch,lam in CFG:
    for seed in range(3):
        r=train(arch,lam,seed); out.append(r)
        json.dump(out, io.open("results/final_acc_union.json","w",encoding="utf-8"), indent=1)
        print("%-14s %4g %5d %8.3f %8.1f%%" % (arch,lam,seed,r["acc"],100*r["union"]), flush=True)
print("\n=== 汇总 ===")
for arch,lam in CFG:
    rs=[r for r in out if r["arch"]==arch and r["lam"]==lam]
    if rs:
        print("  %-14s λ=%-4g acc %.3f±%.3f  并集 %.1f%%"
              % (arch,lam,np.mean([r["acc"] for r in rs]),
                 np.std([r["acc"] for r in rs],ddof=1),100*np.mean([r["union"] for r in rs])))
