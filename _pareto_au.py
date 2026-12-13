"""样本效率轴：acc vs 并集。抗坍缩（eventb）vs 坍缩（eventx），H=1024，3 seeds。"""
import io, json, time, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(6)
H, STEPS, LR, LAM = 1024, 900, 5e-4, 1.0
task = tasks2.get("mqar4")
def train(arch, seed, steps=STEPS):
    torch.manual_seed(seed)
    m,_ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters())+list(head.parameters()), lr=LR)
    lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(7+seed)
    curve=[]
    for step in range(1, steps+1):
        xb,yb = task.make_batch(64, rng)
        opt.zero_grad(set_to_none=True)
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        loss = lossf(lg[:,0], yb[:,0])
        if arch.startswith("eventb") and getattr(m,"soft_rate",None) is not None:
            sr = m.soft_rate
            loss = loss + LAM*((sr-sr.mean())**2).mean()      # 负载均衡
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(head.parameters()),1.0)
        opt.step()
        if step % 300 == 0:
            m.eval()
            with torch.no_grad():
                xe,ye=task.make_batch(256,np.random.default_rng(424242))
                oo=m(xe); acc=float((head(torch.stack([oo[t] for t in task.out_steps],1))[:,0].argmax(1)==ye[:,0]).float().mean())
            m.train(); curve.append(round(acc,3))
    ex = m.extra()
    return {"arch":arch,"seed":seed,"acc":curve[-1],"curve":curve,
            "union":round(float(ex["union_frac"]),4),"pair":round(float(ex["pair_rate"]),5)}
out=[]
print("acc vs 并集帕累托（H=1024, 900 步, lr=5e-4, 3 seeds）")
print("%-16s %5s %8s %9s" % ("arch","seed","acc","并集"))
for f in (0.002, 0.005, 0.01):
    for arch in ("eventx@%g"%f, "eventb@%g"%f):
        for seed in range(3):
            r=train(arch,seed); out.append(r)
            io.open("results/pareto_acc_union.json","w",encoding="utf-8").write(json.dumps(out,indent=1))
            print("%-16s %5d %8.3f %8.2f%%" % (arch,seed,r["acc"],100*r["union"]), flush=True)
print("\n=== 汇总 ===")
for f in (0.002, 0.005, 0.01):
    for kind in ("eventx","eventb"):
        rs=[r for r in out if r["arch"]=="%s@%g"%(kind,f)]
        if not rs: continue
        a=np.mean([r["acc"] for r in rs]); u=np.mean([r["union"] for r in rs])
        print("%-9s f=%-6g acc %.3f  并集 %5.1f%%" % (kind,f,a,100*u))
