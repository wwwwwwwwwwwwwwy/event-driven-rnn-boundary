"""验证「阈值机制的固定开销与 H 无关」：扫四个宽度测前向，并拟合 a + b·H 与 c·H²。

能证伪的点：若固定开销随 H 明显变化，那 §4k 的解释就站不住，交叉点也不能这样预测。
"""
import io, json, os, time
import numpy as np, torch
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
torch.set_flush_denormal(True)
t = tasks2.get("mqar4")
B = 64
ROWSS = []


def timeit(fn, reps=30, warm=5):
    for _ in range(warm):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000


for H in (512, 1024, 2048, 4096):
    rng = np.random.default_rng(0)
    x = t.make_batch(B, rng)[0]
    rec = {"H": H}
    torch.manual_seed(0)
    md, _ = models2.build("dense", t.n_in, H)
    md.train()
    with torch.no_grad():
        rec["dense_ms"] = round(timeit(lambda: md(x)), 2)
    torch.manual_seed(0)
    m, _ = models2.build("eventt@0.002", t.n_in, H)
    m.train()
    with torch.no_grad():
        rec["event_ms"] = round(timeit(lambda: m(x)), 2)
    rec["ratio"] = round(rec["dense_ms"] / rec["event_ms"], 3)
    ROWSS.append(rec)
    print("H=%-5d dense %7.2f  eventt %7.2f  比值 %.3f"
          % (H, rec["dense_ms"], rec["event_ms"], rec["ratio"]), flush=True)

io.open("results/width_scan_forward.json", "w", encoding="utf-8").write(
    json.dumps(ROWSS, indent=1, ensure_ascii=False))

# 拟合：dense ~ c·H²，event ~ a + b·H（用最小二乘）
Hs = np.array([r["H"] for r in ROWSS], float)
den = np.array([r["dense_ms"] for r in ROWSS], float)
ev = np.array([r["event_ms"] for r in ROWSS], float)
c = float(np.sum(den * Hs ** 2) / np.sum(Hs ** 4))
a, b = np.polyfit(Hs, ev, 1)
print("\ndense 拟合 c·H²：c=%.3e" % c)
print("eventt 拟合 a + b·H：a=%.2f ms（截距≈固定开销）, b=%.3e" % (a, b))
print("残差：dense %s" % np.round(den - c * Hs ** 2, 2))
print("残差：event %s" % np.round(ev - (a + b * Hs), 2))
pred = a / (c * Hs ** 2 - b * Hs)
print("预测 eventt 开始快于 dense 的宽度（解 event<dense）：约 H > %.0f" % (b / c))
print("WIDTH_SCAN_OK")
