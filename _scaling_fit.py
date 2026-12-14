"""拟合 ratio(H) = c * H^b，H=512 留出。

同时检查 acc 是否与 H 无关（eventc）以及 dense 在 H=4096 的行为。
"""
import io
import json
import numpy as np

d = json.load(io.open("results/scaling.json", encoding="utf-8"))
rows = d["rows"]


def collect(task, key):
    out = {}
    for r in rows:
        if r["task"] != task:
            continue
        out.setdefault(r["H"], {}).setdefault(r["arm"], []).append(r[key])
    return {h: {a: float(np.mean(v)) for a, v in arms.items()} for h, arms in out.items()}


fits = {}
for task in ("mqar4", "copy8"):
    speed = collect(task, "ms_per_step")
    acc = collect(task, "acc")
    Hs = sorted(speed)
    tr_H = [h for h in Hs if h != 512]
    ho_H = [h for h in Hs if h == 512]

    ratios = {h: speed[h]["dense"] / speed[h]["eventc@16"] for h in Hs}
    x = np.log(np.array(tr_H, dtype=float))
    y = np.log(np.array([ratios[h] for h in tr_H]))
    b, logc = np.polyfit(x, y, 1)
    c = float(np.exp(logc))
    pred = {h: c * h ** b for h in Hs}
    ho = ho_H[0]
    err = 100.0 * (pred[ho] / ratios[ho] - 1.0)
    r2 = 1.0 - np.sum((np.log([ratios[h] for h in tr_H]) - np.log([pred[h] for h in tr_H])) ** 2) / \
        np.sum((np.log([ratios[h] for h in tr_H]) - np.mean(np.log([ratios[h] for h in tr_H]))) ** 2)

    print("=== %s ===" % task)
    print("  ratio(H) = %.4f * H^%.3f   (log-space R2 = %.3f)" % (c, b, r2))
    print("  %-6s %8s %8s %8s" % ("H", "实测", "拟合", "误差"))
    for h in Hs:
        tag = " (留出)" if h == ho else ""
        print("  %-6d %8.3f %8.3f %+7.1f%%%s" % (h, ratios[h], pred[h], 100 * (pred[h] / ratios[h] - 1), tag))
    print("  留出 H=%d 误差 %+.1f%%" % (ho, err))
    print("  acc: dense %s" % {h: round(acc[h]["dense"], 4) for h in Hs})
    print("  acc: eventc %s" % {h: round(acc[h]["eventc@16"], 4) for h in Hs})
    print()
    fits[task] = {"c": c, "b": float(b), "r2_log": float(r2),
                  "ratios": {str(h): round(ratios[h], 3) for h in Hs},
                  "pred": {str(h): round(pred[h], 3) for h in Hs},
                  "heldout_H": ho, "heldout_err_pct": round(float(err), 2),
                  "acc_dense": {str(h): round(acc[h]["dense"], 4) for h in Hs},
                  "acc_eventc": {str(h): round(acc[h]["eventc@16"], 4) for h in Hs}}

io.open("results/scaling_fit.json", "w", encoding="utf-8").write(json.dumps(fits, indent=1, ensure_ascii=False))
print("SCALING_FIT_OK -> results/scaling_fit.json")
