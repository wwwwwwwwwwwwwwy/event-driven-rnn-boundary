"""H=1024 上能不能过 1？直方图的桶数是固定开销的主要来源，扫 bins。

只看前向（选择成本）；K 的稳定性用并集列数 CV 衡量。
"""
import io, json, time
import numpy as np, torch
import models2, tasks2

torch.set_num_threads(10)
t = tasks2.get("mqar4")
B = 64
ROWS = []

for H in (1024, 4096):
    for bins in (8, 16, 32, 64, 128):
        torch.manual_seed(0)
        m, _ = models2.build("eventh@0.002", t.n_in, H, bins=bins)
        m.train()
        rng = np.random.default_rng(0)
        xs = [t.make_batch(B, rng)[0] for _ in range(4)]
        for i in range(3):
            m(xs[i % 4])
        ks = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(30):
                m(xs[i % 4])
                ks.append(m.last_frac * H)
        ms = (time.perf_counter() - t0) / 30 * 1000
        ks = np.array(ks[10:])
        ROWS.append({"H": H, "bins": bins, "ms": round(ms, 2),
                     "k_mean": round(float(ks.mean()), 1),
                     "k_cv": round(float(ks.std(ddof=1) / ks.mean()), 4),
                     "pair": round(float(m.last_pair), 5)})
        print("H=%-5d bins=%-4d  %7.2f ms   并集 %.0f ± %.0f 列 (CV %.2f%%)  率 %.3f%%"
              % (H, bins, ms, ks.mean(), ks.std(ddof=1),
                 100 * ks.std(ddof=1) / ks.mean(), 100 * m.last_pair), flush=True)

# 稠密基线（同进程）
for H in (1024, 4096):
    torch.manual_seed(0)
    m, _ = models2.build("dense", t.n_in, H)
    m.train()
    rng = np.random.default_rng(0)
    xs = [t.make_batch(B, rng)[0] for _ in range(4)]
    for i in range(3):
        m(xs[i % 4])
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(30):
            m(xs[i % 4])
    ms = (time.perf_counter() - t0) / 30 * 1000
    ROWS.append({"H": H, "bins": 0, "ms": round(ms, 2), "k_mean": H, "k_cv": 0.0, "pair": 1.0})
    print("H=%-5d dense      %7.2f ms" % (H, ms), flush=True)

io.open("results/bins_sweep.json", "w", encoding="utf-8").write(
    json.dumps(ROWS, indent=1, ensure_ascii=False))
print("BINS_SWEEP_OK")
