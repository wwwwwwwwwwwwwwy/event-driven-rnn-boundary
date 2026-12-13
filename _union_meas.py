import json, numpy as np, torch
import models2, tasks2
torch.set_num_threads(6)
task = tasks2.get("mqar4")
print("实测并集 vs 放电率（不再手打常数）")
print("%-14s %8s %9s %9s %9s" % ("arch","f_target","每对放电","并集","状态"))
rows=[]
for kind,f in [("eventx",0.0005),("eventx",0.001),("eventx",0.002),("eventx",0.005),
               ("eventx",0.01),("eventx",0.02),("eventx",0.05),
               ("eventf",0.001),("eventf",0.002),("eventf",0.005),("eventf",0.01)]:
    torch.manual_seed(0)
    m,_ = models2.build("%s@%g" % (kind,f), task.n_in, 512)
    m.train()
    rng = np.random.default_rng(0)
    for _ in range(25):
        m(task.make_batch(64, rng)[0])
    ex = m.extra()
    rows.append({"kind":kind,"f_target":f,"pair":round(ex["pair_rate"],6),
                 "union":round(ex["union_frac"],6),"H":512,"B":64})
    print("%-14s %8g %8.3f%% %8.2f%%" % (kind, f, 100*ex["pair_rate"], 100*ex["union_frac"]))
json.dump(rows, open("results/union_measured.json","w"), indent=1)
# 用实测数据重做 B_eff 拟合
print("\n用实测数据反解 B_eff（U = 1-(1-p)^Beff）")
xs=[]; ys=[]
for r in rows:
    p=r["pair"]; U=r["union"]
    if p<=0 or p>=1 or U<=0 or U>=1: continue
    beff = np.log(1-U)/np.log(1-p)
    xs.append(np.log10(p)); ys.append(beff)
    print("  p=%.4f%%  U=%.2f%%  Beff=%.1f" % (100*p,100*U,beff))
xs=np.array(xs); ys=np.array(ys)
A=np.vstack([np.ones_like(xs),xs]).T
coef,_,_,_=np.linalg.lstsq(A,ys,rcond=None)
pred=A@coef; r2=1-((ys-pred)**2).sum()/((ys-ys.mean())**2).sum()
print("\n实测拟合: Beff = %.2f %+.2f*log10(p)   R^2=%.3f   n=%d" % (coef[0],coef[1],r2,len(xs)))
json.dump({"rows":rows,"fit":{"a":round(float(coef[0]),3),"b":round(float(coef[1]),3),
           "r2":round(float(r2),4),"n":len(xs)}}, open("results/beff_fit.json","w"), indent=1)
print("wrote results/beff_fit.json（已用实测替换手打常数）")
