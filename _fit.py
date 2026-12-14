"""拟合 T_dense 与 T_event，再在留出配置上预测 ratio 并报 R²。

T_dense = k_elem*H^2 + k_mm*B*H^2
T_event = c(thr) + k_elem*H^2 + k_mm*density*B*H^2
两者都是线性的，直接最小二乘。
"""
import io
import json
import numpy as np

d = json.load(io.open("results/cost_model_data.json", encoding="utf-8"))
rows = d["rows"]
tr = [r for r in rows if r["split"] == "train"]
ho = [r for r in rows if r["split"] == "heldout"]
thr_set = sorted(set(r["threads"] for r in rows))


def design_dense(pts):
    return np.array([[r["H"] ** 2, r["batch"] * r["H"] ** 2] for r in pts], dtype=float)


def design_event(pts):
    A = []
    for r in pts:
        row = [1.0 if r["threads"] == t else 0.0 for t in thr_set]
        row += [r["H"] ** 2, r["density"] * r["batch"] * r["H"] ** 2]
        A.append(row)
    return np.array(A, dtype=float)


def r2(y, yh):
    y = np.asarray(y, dtype=float)
    yh = np.asarray(yh, dtype=float)
    ss = np.sum((y - y.mean()) ** 2)
    return 1.0 - np.sum((y - yh) ** 2) / ss if ss > 0 else float("nan")


def report(tag, pts, key="wall"):
    dk = "dense_" + key
    ek = "event_" + key
    cd, *_ = np.linalg.lstsq(design_dense(pts), np.array([r[dk] for r in pts], dtype=float), rcond=None)
    ce, *_ = np.linalg.lstsq(design_event(pts), np.array([r[ek] for r in pts], dtype=float), rcond=None)
    pd_ = design_dense(pts) @ cd
    pe_ = design_event(pts) @ ce
    pr = pd_ / pe_
    obs = np.array([r[dk] / r[ek] for r in pts])
    _r = {"dense": float(r2([r[dk] for r in pts], pd_)),
          "event": float(r2([r[ek] for r in pts], pe_)),
          "ratio": float(r2(obs, pr))}
    print("[%s] %-6s n=%2d  R2(dense)=%.3f  R2(event)=%.3f  R2(ratio)=%.3f  MAPE(ratio)=%.1f%%"
          % (tag, key, len(pts), _r["dense"], _r["event"], _r["ratio"],
             100.0 * np.mean(np.abs(pr / obs - 1.0))))
    return cd, ce, pr, obs, _r


print("=== 在训练集上拟合，在训练/留出上评估 ===")
cd, ce, _, _, _rr = report("train-fit", tr, "wall")
print("  k_elem=%.4e  k_mm=%.4e" % (cd[0], cd[1]))
for t, c in zip(thr_set, ce[:len(thr_set)]):
    print("  c(thr=%d)=%.2f ms" % (t, c))
print("  k_elem(event)=%.4e  k_mm(event)=%.4e" % (ce[len(thr_set)], ce[len(thr_set) + 1]))

print()
print("=== 留出配置：预测 vs 实测 ===")
pdh = design_dense(ho) @ cd
peh = design_event(ho) @ ce
prh = pdh / peh
obsh = np.array([r["dense_wall"] / r["event_wall"] for r in ho])
for r, p, o in zip(ho, prh, obsh):
    print("  H=%-5d thr=%-2d B=%-4d K=%-3d  预测 %.3f  实测 %.3f  误差 %+.1f%%"
          % (r["H"], r["threads"], r["batch"], r["K"], p, o, 100 * (p / o - 1)))
print("  留出 R2(ratio) = %.3f   MAPE = %.1f%%" % (r2(obsh, prh), 100 * np.mean(np.abs(prh / obsh - 1))))

print()
print("=== 同一套训练参数在训练集上（拟合质量）===")
report("in-sample", tr, "wall")

out = {"thr_set": thr_set, "dense_coef": list(map(float, cd)), "event_coef": list(map(float, ce)),
       "train_r2": _rr, "heldout_r2": float(r2(obsh, prh)),
       "heldout_mape": float(100 * np.mean(np.abs(prh / obsh - 1))),
       "heldout_rows": [{"H": r["H"], "threads": r["threads"], "batch": r["batch"], "K": r["K"],
                         "pred": round(float(p), 3), "obs": round(float(o), 3)}
                        for r, p, o in zip(ho, prh, obsh)]}
io.open("results/cost_model_fit.json", "w", encoding="utf-8").write(
    json.dumps(out, indent=1, ensure_ascii=False))
print("\nFIT_OK -> results/cost_model_fit.json")
