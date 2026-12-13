"""§4j 假设：逐块恶化来自 OpenMP 线程池状态（不是数据、不是内存、不是 GC）。

判据：每块之间重建线程池（set_num_threads(1) -> set_num_threads(N)）。
- 若耗时回到起点并保持，线程池确认；
- 若仍单调恶化，线程池排除。
对照：results/abba16_h1024.json（同配置、不重置的 16 块）。
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

NTH = int(os.environ.get("THREADS", "10"))
RESET = os.environ.get("RESET", "1") == "1"
H = int(os.environ.get("H", "1024"))
BATCH, STEPS, N_BLOCKS = 64, 120, 16
ARM = "eventh@0.002"
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()

torch.set_num_threads(NTH)
torch.manual_seed(0)
m, _ = models2.build(ARM, task.n_in, H)
head = nn.Linear(H, task.n_classes)
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
rng = np.random.default_rng(1234)


def run_block(steps):
    t0 = time.perf_counter()
    for _ in range(steps):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
    return (time.perf_counter() - t0) / steps * 1000


run_block(20)
print("warmup done | 并集 %.2f%% | reset=%s threads=%d"
      % (100 * m.extra()["union_frac"], RESET, NTH), flush=True)

rows = []
for b in range(N_BLOCKS):
    if RESET:
        torch.set_num_threads(1)
        torch.set_num_threads(NTH)
    ms = run_block(STEPS)
    ex = m.extra()
    rows.append({"block": b, "ms": round(ms, 2), "union": ex["union_frac"],
                 "pair": ex["pair_rate"], "segments": ex["segments"]})
    print("[b%02d] %7.2f ms  并集 %.2f%%  率 %.3f%%  段数 %.0f"
          % (b, ms, 100 * ex["union_frac"], 100 * ex["pair_rate"], ex["segments"]), flush=True)

out = os.environ.get("OUT_JSON", "results/reset_test.json")
io.open(out, "w", encoding="utf-8").write(json.dumps(
    {"arm": ARM, "H": H, "threads": NTH, "reset": RESET, "rows": rows},
    indent=1, ensure_ascii=False))

ms = np.array([r["ms"] for r in rows])
k = np.array([r["block"] for r in rows])
print("\n%.1f -> %.1f ms (%+.0f%%)  CV %.1f%%  corr(block,ms) %+.3f"
      % (ms[0], ms[-1], 100 * (ms[-1] / ms[0] - 1),
         100 * ms.std(ddof=1) / ms.mean(), np.corrcoef(k, ms)[0, 1]))
print("RESET_TEST_OK")
