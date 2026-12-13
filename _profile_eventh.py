"""profile：eventh 的前向把时间花在哪（H=1024 与 4096），结果落盘。"""
import io, json, os
import numpy as np
import torch
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
t = tasks2.get("mqar4")
B = 64
REPS = 5

out = {}
for H in (1024, 4096):
    torch.manual_seed(0)
    m, _ = models2.build("eventh@0.002", t.n_in, H)
    m.train()
    rng = np.random.default_rng(0)
    x = t.make_batch(B, rng)[0]
    for _ in range(3):
        m(x)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        for _ in range(REPS):
            m(x)
    rows = []
    total = 0.0
    for ev in prof.key_averages():
        if ev.self_cpu_time_total <= 0:
            continue
        rows.append({"op": ev.key,
                     "self_ms": round(ev.self_cpu_time_total / 1000.0, 3),
                     "calls": int(ev.count),
                     "us_per_call": round(ev.self_cpu_time_total / max(ev.count, 1), 2)})
        total += ev.self_cpu_time_total
    rows.sort(key=lambda r: -r["self_ms"])
    out[str(H)] = {"batch": B, "reps": REPS, "T": None, "total_ms": round(total / 1000.0, 2),
                   "per_forward_ms": round(total / 1000.0 / REPS, 2), "rows": rows[:20]}

# T 从 aten::mm 的调用数推出来（每步 1 次）
for H in ("1024", "4096"):
    mm = [r for r in out[H]["rows"] if r["op"] == "aten::mm"]
    if mm:
        T = mm[0]["calls"] // REPS
        out[H]["T"] = T
        out[H]["per_step_ms"] = round(out[H]["per_forward_ms"] / T, 3)

json.dump(out, io.open("results/profile_eventh.json", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("T =", out["1024"]["T"])
for H in ("1024", "4096"):
    d = out[H]
    print("H=%s  per-forward %.2f ms  per-step %.3f ms" % (H, d["per_forward_ms"], d["per_step_ms"]))
print("PROFILE_OK")
