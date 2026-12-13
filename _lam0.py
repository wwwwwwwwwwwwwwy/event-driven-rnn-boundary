"""关键对照：λ=0 时 eventb 是否退化为 eventx（应回到 0.16）。"""
import io, json, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(2)
H, STEPS, LR, BIAS_LR = 1024, 900, 5e-4, 1e-5
task = tasks2.get("mqar4")
def train(arch, lam, seed):
    torch.manual_seed(seed)
    m,_ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    groups=[{"params":[p for n,p in m.named_parameters() if n!="bias"]+list(head.parameters()),"lr":LR}]
    if hasattr(m,"bias"): groups.append({"params":[m.bias],"lr":BIAS_LR})
    opt=torch.optim.Adam(groups)
    lossf=nn.CrossEntropyLoss(); rng=np.random.default_rng(7+seed)
    for step in range(1, STEPS+1):
        xb,yb=task.make_batch(64,rng)
        opt.zero_grad(set_to_none=True)
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        loss=lossf(lg[:,0],yb[:,0])
        if lam>0 and getattr(m,"soft_rate",None) is not None:
            sr=m.soft_rate; loss=loss+lam*((sr-sr.mean())**2).mean()
        loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        xe,ye=task.make_batch(256,np.random.default_rng(424242))
        oo=m(xe); acc=float((head(torch.stack([oo[t] for t in task.out_steps],1))[:,0].argmax(1)==ye[:,0]).float().mean())
    ex=m.extra()
    return {"arch":arch,"lam":lam,"seed":seed,"acc":round(acc,4),"union":round(float(ex["union_frac"]),4)}
print("λ=0 对照（若 eventb 退化为 eventx，应回到 ~0.16）")
print("对照基准：eventx@0.002 acc 0.160 / 并集 2.15%")
out=[]
for lam in (0.0, 0.01):
    r=train("eventb@0.002", lam, 0); out.append(r)
    print("  λ=%-5g acc %.3f  并集 %.1f%%" % (lam, r["acc"], 100*r["union"]), flush=True)
json.dump(out, open("results/balance_lambda0.json","w"), indent=1)
print("wrote results/balance_lambda0.json")
