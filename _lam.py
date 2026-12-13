"""λ 扫描：确认「抗坍缩失败」不是因为我拍的 λ=1.0 太大。"""
import io, json, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(2)
H, STEPS, LR = 1024, 900, 5e-4
task = tasks2.get("mqar4")
def train(lam, seed):
    torch.manual_seed(seed)
    m,_ = models2.build("eventb@0.002", task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters())+list(head.parameters()), lr=LR)
    lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(7+seed)
    for step in range(1, STEPS+1):
        xb,yb = task.make_batch(64, rng)
        opt.zero_grad(set_to_none=True)
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        loss = lossf(lg[:,0], yb[:,0])
        sr = m.soft_rate
        loss = loss + lam*((sr-sr.mean())**2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(head.parameters()),1.0)
        opt.step()
    m.eval()
    with torch.no_grad():
        xe,ye=task.make_batch(256,np.random.default_rng(424242))
        oo=m(xe); acc=float((head(torch.stack([oo[t] for t in task.out_steps],1))[:,0].argmax(1)==ye[:,0]).float().mean())
    ex=m.extra()
    return {"lam":lam,"seed":seed,"acc":round(acc,4),"union":round(float(ex["union_frac"]),4)}
out=[]
print("λ 扫描（f=0.002, H=1024, 2 seeds）—— 对照：eventx acc 0.160 / 并集 2.2%")
for lam in (1.0, 0.1, 0.01):
    for seed in (0,1):
        r=train(lam,seed); out.append(r)
        print("  λ=%-5g seed%d  acc %.3f  并集 %.1f%%" % (lam,seed,r["acc"],100*r["union"]), flush=True)
json.dump(out, open("results/balance_lambda.json","w"), indent=1)
print("\n按 λ 汇总：")
for lam in (1.0,0.1,0.01):
    rs=[r for r in out if r["lam"]==lam]
    print("  λ=%-5g acc %.3f  并集 %.1f%%" % (lam, np.mean([r["acc"] for r in rs]), 100*np.mean([r["union"] for r in rs])))
