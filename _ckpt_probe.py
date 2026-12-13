import io, json
import torch

saved = torch.load("results/ckpt_eventh_1024.pt", map_location="cpu", weights_only=False)
EPS = 1.1754944e-38
out = {}
for tag in (360, 1200):
    st = saved["opt_%d" % tag]
    rows = []
    for pid, v in st["state"].items():
        for name in ("exp_avg", "exp_avg_sq"):
            x = v.get(name)
            if x is None:
                continue
            a = x.abs()
            n_zero = int((a == 0).sum())
            n_den = int(((a < EPS) & (a > 0)).sum())
            rows.append({"param": str(pid), "tensor": name, "numel": int(a.numel()),
                         "zeros": n_zero, "denormals": n_den,
                         "min": float(a.min()), "max": float(a.max())})
    out[str(tag)] = rows

json.dump(out, io.open("results/ckpt_denorm.json", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)

for tag in ("360", "1200"):
    w = [r for r in out[tag] if r["param"] == "0" and r["tensor"] == "exp_avg"]
    if w:
        r = w[0]
        print("step %s  W.exp_avg: numel %d  zeros %d  denormals %d  (%.1f%%)"
              % (tag, r["numel"], r["zeros"], r["denormals"],
                 100.0 * r["denormals"] / r["numel"]))
print("CKPT_DENORM_OK")
