import io, json
import numpy as np
d = json.load(io.open("results/abba16_h2048_ftz.json", encoding="utf-8"))
ev = [r["ms"] for r in d["rows"] if r["arm"] == "eventh@0.002"]
dn = [r["ms"] for r in d["rows"] if r["arm"] == "dense"]
ev, dn = np.array(ev), np.array(dn)
print("dense  %.1f ± %.1f  CV %.1f%%" % (dn.mean(), dn.std(ddof=1), 100*dn.std(ddof=1)/dn.mean()))
print("eventh %.1f ± %.1f  CV %.1f%%" % (ev.mean(), ev.std(ddof=1), 100*ev.std(ddof=1)/ev.mean()))
print("整段比值 mean(dense)/mean(eventh) = %.3f" % (dn.mean()/ev.mean()))
print("逐块比值:", " ".join("%.2f" % x for x in dn/ev))
print("前8块比值 %.3f | 后8块比值 %.3f"
      % (dn[:8].mean()/ev[:8].mean(), dn[8:].mean()/ev[8:].mean()))
