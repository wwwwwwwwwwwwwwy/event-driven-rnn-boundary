"""用所有 ABBA 数据算：两臂逐块耗时的变异系数（CV）。

假设：稀疏路径由许多小算子组成，对机器状态远比一次大 BLAS 敏感，
所以它的逐块方差远大于稠密——单次比值因此不可靠。
"""
import glob, io, json, os
import numpy as np

ROWS = []
for p in sorted(glob.glob("results/timing_abba*.json")) + sorted(glob.glob("results/abba_frozen*.json")):
    d = json.load(io.open(p, encoding="utf-8"))
    if "dense_ms" not in d or "event_ms" not in d:
        continue
    dm = np.array(d["dense_ms"], float)
    em = np.array(d["event_ms"], float)
    ROWS.append({
        "file": os.path.basename(p),
        "H": d.get("H", 1024),
        "n": len(dm),
        "dense_mean": dm.mean(), "dense_cv": dm.std(ddof=1) / dm.mean(),
        "event_mean": em.mean(), "event_cv": em.std(ddof=1) / em.mean(),
        "ratio": d.get("ratio_mean"),
    })

print("%-42s %6s %4s %9s %8s %9s %8s %7s" % ("file", "H", "n", "dense ms", "CV", "event ms", "CV", "ratio"))
for r in ROWS:
    print("%-42s %6d %4d %9.1f %7.1f%% %9.1f %7.1f%% %7.3f"
          % (r["file"], r["H"], r["n"], r["dense_mean"], 100 * r["dense_cv"],
             r["event_mean"], 100 * r["event_cv"], r["ratio"] or 0))

dcv = np.array([r["dense_cv"] for r in ROWS])
ecv = np.array([r["event_cv"] for r in ROWS])
print("\n平均 CV：dense %.1f%%  event %.1f%%   event/dense = %.1f×"
      % (100 * dcv.mean(), 100 * ecv.mean(), ecv.mean() / dcv.mean()))
print("最大 CV：dense %.1f%%  event %.1f%%" % (100 * dcv.max(), 100 * ecv.max()))

json.dump([{k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in r.items()} for r in ROWS],
          io.open("results/cv_analysis.json", "w", encoding="utf-8"), indent=1)
print("CV_OK")
