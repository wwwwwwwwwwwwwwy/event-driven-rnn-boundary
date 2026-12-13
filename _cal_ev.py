import time, numpy as np, torch, torch.nn as nn, json
import models2, tasks2
torch.set_num_threads(6)
task = tasks2.get("mqar4")
def train(arch, lr, H=512, steps=1200, seed=0):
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
    return {"arch":arch,"lr":lr,"acc":curve[-1],"ms":round(ms,2),"union":ex.get("union_frac",1.0),"curve":curve}
print("H=512 mqar4 1200步：让事件驱动臂也各自找最优 lr")
print("%-14s %9s %8s %8s %9s %9s" % ("arch","lr","acc","并集","ms/step","曲线"))
res=[]
for arch in ("eventf@0.01","eventf@0.002"):
    for lr in (2e-4, 5e-4):
        r=train(arch,lr); res.append(r)
        print("%-14s %9g %8.3f %7.1f%% %9.2f %9s" % (arch,lr,r["acc"],100*r["union"],r["ms"],r["curve"]))
json.dump(res, open("results/event_h512_lr.json","w"), indent=1)
print("\n对照（前面已测）：")
print("  dense  lr=2e-4  acc 0.359  26.18 ms/step")
