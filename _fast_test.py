import time, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(6)
task = tasks2.get("mqar4")
print("H=512  mqar4  1200 步  lr=1e-3   （对照：H=256 dense 0.316）")
print("%-14s %8s %9s %9s %9s" % ("arch","并集","acc","ms/step","曲线"))
def train(arch, H=512, steps=1200, lr=1e-3):
    torch.manual_seed(0)
    m,_ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters())+list(head.parameters()), lr=lr)
    lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(7)
    t0=time.perf_counter(); curve=[]
    for step in range(1, steps+1):
        xb,yb = task.make_batch(64, rng)
        opt.zero_grad(set_to_none=True)
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        loss=lossf(lg[:,0], yb[:,0]); loss.backward(); opt.step()
        if step % 300 == 0:
            m.eval()
            with torch.no_grad():
                xe,ye=task.make_batch(256,np.random.default_rng(424242))
                oo=m(xe); acc=float((head(torch.stack([oo[t] for t in task.out_steps],1))[:,0].argmax(1)==ye[:,0]).float().mean())
            m.train(); curve.append(round(acc,3))
    ms=(time.perf_counter()-t0)/steps*1000
    ex=m.extra()
    print("%-14s %7.1f%% %9.3f %9.2f %9s" % (arch, 100*ex.get("union_frac",1.0), curve[-1], ms, curve))
    return {"arch":arch,"union":ex.get("union_frac",1.0),"acc":curve[-1],"ms":ms}
res=[]
for a in ("dense","eventf@0.01","eventf@0.002","eventf@0.0005"):
    res.append(train(a))
import json, os
os.makedirs("results",exist_ok=True)
json.dump(res, open("results/fast_variant.json","w"), indent=1)
print("wrote results/fast_variant.json")
