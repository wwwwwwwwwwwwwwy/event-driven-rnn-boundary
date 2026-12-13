"""计时前的前置基准：dense 前向 30 步，若明显偏离历史值就拒绝开跑。

历史值（H=1024，10 线程，no_grad）：约 7.8 ms（eventt_compile.json 的 dense 是 7.05~7.82）。
超过 1.5 倍即判定机器状态异常，避免把「机器变慢」记成「实验效应」。
"""
import io, json, os, sys
import numpy as np, torch
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
H = int(os.environ.get("H", "1024"))
EXPECT = float(os.environ.get("EXPECT_MS", "7.8"))
TOL = float(os.environ.get("TOL", "1.5"))
task = tasks2.get("mqar4")

torch.manual_seed(0)
m, _ = models2.build("dense", task.n_in, H)
m.train()
rng = np.random.default_rng(0)
x = task.make_batch(64, rng)[0]
with torch.no_grad():
    for _ in range(5):
        m(x)
    t0 = __import__("time").perf_counter()
    for _ in range(30):
        m(x)
    ms = (__import__("time").perf_counter() - t0) / 30 * 1000

ratio = ms / EXPECT
ok = ratio <= TOL
print("dense 前向 %.2f ms（期望 %.2f，上限 %.2f×）→ %s"
      % (ms, EXPECT, TOL, "OK" if ok else "TOO SLOW，拒绝开跑"))
out = {"H": H, "dense_ms": round(ms, 2), "expected": EXPECT, "ratio": round(ratio, 2), "ok": ok}
io.open("results/precheck.json", "w", encoding="utf-8").write(json.dumps(out, indent=1))
sys.exit(0 if ok else 3)
