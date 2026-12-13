"""确认：修好 thr 梯度路径后的 eventb（λ=0）在 3 seeds 下是否稳定超过 eventx。"""
import io, json, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(6)
H, STEPS, LR = 1024, 900, 5e-4
task = tasks2.get("mqar4")
def train(arch, seed):
    torch.manual_seed(seed)
    m,_ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters())+list(head.parameters()), lr=LR)
    lossf=nn.CrossEntropyLoss(); rng=np.random.default_rng(7+seed)
    for step in range(1, STEPS+1):
        xb,yb=task.make_batch(64,rng)
        opt.zero_grad(set_to_none=True)
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        loss=lossf(lg[:,0],yb[:,0]); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        xe,ye=task.make_batch(256,np.random.default_rng(424242))
        oo=m(xe); acc=float((head(torch.stack([oo[t] for t in task.out_steps],1))[:,0].argmax(1)==ye[:,0]).float().mean())
    ex=m.extra()
    return {"arch":arch,"seed":seed,"acc":round(acc,4),"union":round(float(ex["union_frac"]),4)}
out=[]
print("eventb（λ=0，thr 不 detach）× 3 seeds  —— 对照 eventx 0.160@2.15% / dense 0.312@100%")
for seed in range(3):
    r=train("eventb@0.002", seed); out.append(r)
    json.dump(out, io.open("results/eventb_fixed.json","w",encoding="utf-8"), indent=1)
    print("  seed%d acc %.3f  并集 %.1f%%" % (seed,r["acc"],100*r["union"]), flush=True)
a=np.array([r["acc"] for r in out]); u=np.array([r["union"] for r in out])
print("\neventb n=%d  acc %.3f±%.3f  并集 %.1f±%.1f%%" % (len(out),a.mean(),a.std(ddof=1),100*u.mean(),100*u.std(ddof=1)))
print("对照 eventx n=3  acc 0.160  并集 2.15%")
print("对照 dense  n=8  acc 0.312  并集 100%")
