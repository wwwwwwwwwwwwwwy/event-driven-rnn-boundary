import io, json
import numpy as np
for tag, p, steps in (("H=1024", "results/abba16_h1024.json", 120),
                      ("H=2048", "results/abba16.json", 120),
                      ("H=4096", "results/abba16_h4096.json", 80)):
    d = json.load(io.open(p, encoding="utf-8"))
    ev = [r for r in d["rows"] if r["arm"] == "eventh@0.002"]
    dn = [r for r in d["rows"] if r["arm"] == "dense"]
    ms = np.array([r["ms"] for r in ev])
    print("%-7s %d 块 x %d 步" % (tag, len(ev), steps))
    print("   eventh:", " ".join("%.0f" % x for x in ms))
    print("   dense :", " ".join("%.0f" % r["ms"] for r in dn))
    print("   并集  :", " ".join("%.1f" % (100*r["union"]) for r in ev))
    print("   段数  :", " ".join("%.0f" % (r["segments"] or 0) for r in ev))
    # 找第一个超过首块 1.15 倍的位置
    thr = ms[0] * 1.15
    idx = next((i for i, x in enumerate(ms) if x > thr), None)
    print("   首次 > 首块 1.15 倍: 块 %s (第 %s 步)" % (idx, (idx+1)*steps if idx is not None else "—"))
