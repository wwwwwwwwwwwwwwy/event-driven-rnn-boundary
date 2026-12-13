"""量每步并集列数（跨 batch 的 union）并落盘——复审指出 §4g 的 K 没有 artifact。"""
import io, json
import numpy as np, torch
import models2, tasks2

torch.set_num_threads(10)
t = tasks2.get("mqar4")
out = {}
for H, B in ((4096, 64), (512, 32)):
    torch.manual_seed(0)
    m, _ = models2.build("eventh@0.002", t.n_in, H)
    m.train()
    rng = np.random.default_rng(0)
    ks, pr = [], []
    for _ in range(200):
        xb, _ = t.make_batch(B, rng)
        m(xb)
        ks.append(m.last_frac * H)
        pr.append(m.last_pair)
    ks = np.array(ks[100:])
    pr = np.array(pr[100:])
    out[str(H)] = {
        "H": H, "batch": B, "n": int(len(ks)),
        "k_mean": round(float(ks.mean()), 1),
        "k_sd": round(float(ks.std(ddof=1)), 1),
        "k_min": round(float(ks.min()), 1),
        "k_max": round(float(ks.max()), 1),
        "k_cv": round(float(ks.std(ddof=1) / ks.mean()), 4),
        "pair_mean": round(float(pr.mean()), 5),
    }
    print("H=%-5d B=%-3d  并集列数 %.0f ± %.0f (CV %.2f%%)  min %.0f max %.0f  率 %.3f%%"
          % (H, B, ks.mean(), ks.std(ddof=1), 100 * ks.std(ddof=1) / ks.mean(),
             ks.min(), ks.max(), 100 * pr.mean()))
io.open("results/k_dist.json", "w", encoding="utf-8").write(json.dumps(out, indent=1, ensure_ascii=False))
print("K_DIST_OK")
