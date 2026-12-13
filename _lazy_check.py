"""验证 EventLazyRNN 在 R=1 时与 EventTensorRNN 数值等价，并测惰性步的成本。"""
import os, time
import numpy as np, torch
import models2, models_lazy, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
torch.set_flush_denormal(True)
t = tasks2.get("mqar4")
B = 64
H = int(os.environ.get("H", "1024"))

# --- 1) 数值等价 ---
rng = np.random.default_rng(0)
x = t.make_batch(B, rng)[0]
torch.manual_seed(0)
m1, _ = models2.build("eventt@0.002", t.n_in, H)
m1.train()
with torch.no_grad():
    o1 = m1(x)[-1]
torch.manual_seed(0)
sd = {k: v.clone() for k, v in m1.state_dict().items()}
m2 = models_lazy.EventLazyRNN(t.n_in, H, R=1)
m2.load_state_dict(sd)
m2.train()
with torch.no_grad():
    o2 = m2(x)[-1]
d = (o1 - o2).abs().max().item()
print("R=1 与 eventt 的 max|Δ| = %.3e  %s" % (d, "OK" if d < 1e-6 else "MISMATCH"))

# --- 2) 成本 ---
def timeit(fn, reps=20, warm=3):
    for _ in range(warm):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000


torch.manual_seed(0)
md, _ = models2.build("dense", t.n_in, H)
md.train()
with torch.no_grad():
    dms = timeit(lambda: md(x))
print("\ndense %.2f ms" % dms)

rows = []
for R in (1, 2, 4, 8):
    torch.manual_seed(0)
    m = models_lazy.EventLazyRNN(t.n_in, H, R=R)
    m.train()
    with torch.no_grad():
        ms = timeit(lambda: m(x))
    rows.append({"R": R, "ms": round(ms, 2), "ratio": round(dms / ms, 3)})
    print("R=%-2d  %7.2f ms  比值 %.3f  (相对 R=1 %+.0f%%)"
          % (R, ms, dms / ms, 100 * (ms / rows[0]["ms"] - 1)), flush=True)

import io, json
io.open("results/lazy_cost.json", "w", encoding="utf-8").write(
    json.dumps({"H": H, "dense_ms": round(dms, 2), "numeric_max_delta": d, "rows": rows},
               indent=1, ensure_ascii=False))
print("LAZY_SMOKE_OK")
