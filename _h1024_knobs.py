"""H=1024 的差距能补多少？逐个关掉 O(BH) 的组件，看比值上限。

dense 前向 7.82 ms，eventt 17.62 ms，要让比值到 1 得省掉 56%。
这里把每个可关的组件单独关掉，量化它值多少。
"""
import io, json, os, time
import numpy as np, torch
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
torch.set_flush_denormal(True)
t = tasks2.get("mqar4")
B = 64
H = int(os.environ.get("H", "1024"))


def timeit(fn, reps=30, warm=5):
    for _ in range(warm):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000


rng = np.random.default_rng(0)
x = t.make_batch(B, rng)[0]
rows = []

torch.manual_seed(0)
md, _ = models2.build("dense", t.n_in, H)
md.train()
with torch.no_grad():
    dms = timeit(lambda: md(x))
rows.append({"variant": "dense（下界）", "ms": round(dms, 2), "ratio": 1.0})
print("dense %.2f ms" % dms)

VARIANTS = [
    ("eventt 默认（STE + 64 桶）", dict()),
    ("关掉 STE（只有 mask）", dict(use_ste=False)),
    ("16 桶", dict(bins=16)),
    ("32 桶", dict(bins=32)),
    ("关 STE + 16 桶", dict(use_ste=False, bins=16)),
]

for name, kw in VARIANTS:
    torch.manual_seed(0)
    m, _ = models2.build("eventt@0.002", t.n_in, H, **kw)
    m.train()
    with torch.no_grad():
        ms = timeit(lambda: m(x))
    rows.append({"variant": name, "ms": round(ms, 2), "ratio": round(dms / ms, 3)})
    print("%-24s %7.2f ms  比值 %.3f" % (name, ms, dms / ms), flush=True)

best = min((r for r in rows if r["variant"] != "dense（下界）"), key=lambda r: r["ms"])
print("\n最好的一档：%s  %.2f ms  比值 %.3f" % (best["variant"], best["ms"], best["ratio"]))
print("要到 1 还需要再省 %.0f%%" % (100 * (1 - dms / best["ms"])))
io.open("results/h1024_knobs.json", "w", encoding="utf-8").write(
    json.dumps({"H": H, "batch": B, "rows": rows}, indent=1, ensure_ascii=False))
print("KNOBS_OK")
