import numpy as np, json
# 用实测并集反解"有效 batch"：U = 1-(1-f)^Beff  =>  Beff = ln(1-U)/ln(1-f)
data = [(0.001,0.048),(0.002,0.089),(0.005,0.181),(0.01,0.352),(0.02,0.492),(0.05,0.775)]
print("f       实测U    iid U(Beff=64)  反解 Beff")
rows=[]
for f,U in data:
    iid = 1-(1-f)**64
    beff = np.log(1-U)/np.log(1-f)
    rows.append({"f":f,"U":U,"iid":round(iid,4),"b_eff":round(beff,2)})
    print("%-6.3f  %6.1f%%   %6.1f%%        %6.2f" % (f,100*U,100*iid,beff))
fs=np.array([r["f"] for r in rows]); bs=np.array([r["b_eff"] for r in rows])
# 对数线性拟合 Beff = a + b*log10(f)
x=np.log10(fs)
A=np.vstack([np.ones_like(x),x]).T
coef,_,_,_=np.linalg.lstsq(A,bs,rcond=None)
pred=A@coef
r2=1-((bs-pred)**2).sum()/((bs-bs.mean())**2).sum()
print("\n拟合: Beff = %.2f %+.2f * log10(f)   R^2=%.3f" % (coef[0],coef[1],r2))
print("含义：f 从 0.1%% 增到 5%%，有效 batch 从 %.1f 掉到 %.1f —— 放电在样本间高度相关（少数"热门"神经元被反复选中）" % (bs[0],bs[-1]))
json.dump({"rows":rows,"fit":{"a":round(float(coef[0]),3),"b":round(float(coef[1]),3),"r2":round(float(r2),4)}},
          open("results/beff_fit.json","w"), indent=1)
print("\nwrote results/beff_fit.json")
