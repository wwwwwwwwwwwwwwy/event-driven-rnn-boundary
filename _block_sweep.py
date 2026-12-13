"""块稀疏扫描：不同块数 G 与块稀疏度下的 acc 与并集。
K_blocks = round(f_block*G) 至少为 1，所以 G=8 最早只能到 12.5%。
"""
import io, json, time, numpy as np, torch, torch.nn as nn
import models2, models3, tasks2
torch.set_num_threads(6)
H, STEPS, LR = 1024, 900, 1e-4
task = tasks2.get("mqar4")
def train(arch, mod, seed):
    torch.manual_seed(seed)
    m = mod.build(arch, task.n_in, H)
    if isinstance(m, tuple): m = m[0]
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters())+list(head.parameters()), lr=LR)
    lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(7+seed)
    t0=time.perf_counter()
    for step in range(1, STEPS+1):
        xb,yb = task.make_batch(64, rng)
        opt.zero_grad(set_to_none=True)
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        loss=lossf(lg[:,0],yb[:,0]); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(head.parameters()),1.0)
        opt.step()
    ms=(time.perf_counter()-t0)/STEPS*1000
    m.eval()
    with torch.no_grad():
        xe,ye=task.make_batch(256,np.random.default_rng(424242))
        oo=m(xe); acc=float((head(torch.stack([oo[t] for t in task.out_steps],1))[:,0].argmax(1)==ye[:,0]).float().mean())
    ex=m.extra() if hasattr(m,"extra") else {}
    return {"arch":arch,"seed":seed,"acc":round(acc,4),"ms":round(ms,2),
            "union":round(float(ex.get("union_frac",1.0)),4)}
CFG = [("dense", models2)] + [("block@%df%s"%(g,fb), models3)
      for g,fb in ((8,0.125),(16,0.0625),(32,0.0625),(32,0.03125),(64,0.03125))]
out=[]
print("块稀疏扫描（H=1024, 900 步, lr=1e-4, 2 seeds）")
print("%-18s %5s %8s %9s %8s" % ("arch","seed","acc","并集","ms"))
try:
    for arch,mod in CFG:
        for seed in (0,1):
            r=train(arch,mod,seed); out.append(r)
            json.dump(out, io.open("results/block_sweep.json","w",encoding="utf-8"), indent=1)
            print("%-18s %5d %8.3f %8.2f%% %8.2f" % (arch,seed,r["acc"],100*r["union"],r["ms"]), flush=True)
except Exception as e:
    print("中断:", repr(e)[:200])
print("\n=== 汇总 ===")
for arch,_ in CFG:
    rs=[r for r in out if r["arch"]==arch]
    if rs:
        print("  %-18s n=%d acc %.3f  并集 %5.1f%%  %.1f ms" % (arch,len(rs),
              np.mean([r["acc"] for r in rs]),100*np.mean([r["union"] for r in rs]),
              np.mean([r["ms"] for r in rs])))
