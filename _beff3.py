import json, numpy as np
d=json.load(open("results/union_measured.json"))
xs=[];ys=[];rows=[]
print("只用精确 top-K（eventx）的 7 个点重拟合")
for r in d:
    if r["kind"]!="eventx": continue
    p=r["pair"]; U=r["union"]
    beff=np.log(1-U)/np.log(1-p)
    xs.append(np.log10(p)); ys.append(beff)
    rows.append({"f":r["f_target"],"pair":p,"U":U,"b_eff":round(beff,2)})
    print("  p=%.3f%%  U=%5.2f%%  Beff=%.1f" % (100*p,100*U,beff))
xs=np.array(xs);ys=np.array(ys)
A=np.vstack([np.ones_like(xs),xs]).T
coef,_,_,_=np.linalg.lstsq(A,ys,rcond=None)
pred=A@coef; r2=1-((ys-pred)**2).sum()/((ys-ys.mean())**2).sum()
print("\nBeff = %.2f %+.2f*log10(p)   R^2=%.4f  n=%d" % (coef[0],coef[1],r2,len(xs)))
print("单调性: %.1f -> %.1f （p 从 %.3f%% 到 %.1f%%）" % (ys[0],ys[-1],100*rows[0]["pair"],100*rows[-1]["pair"]))
json.dump({"rows":rows,"fit":{"a":round(float(coef[0]),3),"b":round(float(coef[1]),3),
           "r2":round(float(r2),4),"n":len(xs)},
           "note":"只含精确 top-K 的可控点；控制器版因放电率饱和被排除",
           "all_measured":d}, open("results/beff_fit.json","w"), indent=1)
print("wrote results/beff_fit.json")
