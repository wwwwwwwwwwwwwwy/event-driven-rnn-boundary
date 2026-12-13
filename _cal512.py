import time, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(6)
task = tasks2.get("mqar4")
print("稠密臂在 H=512 上的学习率校准（1200 步）—— 这是刚才那个对比缺失的对照")
print("%-10s %8s %9s %9s" % ("lr","acc","ms/step","曲线"))
def train(lr, H=512, steps=1200):
    torch.manual_seed(0)
    m,_ = models2.build("dense", task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters())+list(head.parameters()), lr=lr)
    lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(7)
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
    print("%-10g %8.3f %9.2f %9s" % (lr, curve[-1], ms, curve))
    return {"lr":lr,"acc":curve[-1],"ms":ms,"curve":curve}
res=[train(lr) for lr in (2e-4, 5e-4, 1e-3, 3e-3)]
import json
json.dump(res, open("results/dense_h512_lr.json","w"), indent=1)
best=max(res,key=lambda r:r["acc"])
print("\n最优 lr=%g acc=%.3f   （刚才用 1e-3 只有 %.3f）" % (best["lr"],best["acc"],res[2]["acc"]))
