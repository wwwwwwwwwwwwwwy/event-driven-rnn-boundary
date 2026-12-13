import io, json
import numpy as np
d = json.load(io.open("results/f_sweep_h2048.json", encoding="utf-8"))
ref = (np.mean(d["dense_before"]) + np.mean(d["dense_after"])) / 2
rows = [(100 * r["union"], ref / r["ms"]) for r in d["rows"]]
print("%-8s %-10s %-8s" % ("并集%", "比值", "ms"))
for u, r in rows:
    print("%-8.2f %-10.3f" % (u, r))
u = np.array([x[0] for x in rows]); rr = np.array([x[1] for x in rows])
k, b = np.polyfit(u, rr, 1)
print("\n拟合 比值 = %.4f * 并集%% + %.3f   (R^2 = %.3f)" % (k, b, np.corrcoef(u, rr)[0,1]**2))
print("并集每涨 1 个百分点，比值变化 %.4f" % k)
print("并集从 8%% 到 12%% 的预测变化：%+.1f%%" % (100 * (4 * k) / (k * 8 + b)))
