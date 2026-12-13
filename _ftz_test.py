"""§4j 的修法验证：denormal 是原因，torch.set_flush_denormal(True) 应该消除逐块恶化。

对照：results/abba16_h1024.json（同配置、未开 FTZ：56.2 -> 69.3，+23%）
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

NTH = int(os.environ.get("THREADS", "10"))
H = int(os.environ.get("H", "1024"))
BATCH, STEPS, N_BLOCKS = 64, 120, 16
ARM = "eventh@0.002"
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()

torch.set_num_threads(NTH)
ok = torch.set_flush_denormal(True)
print("set_flush_denormal(True) ->", ok, flush=True)
print("denormals are zeroed:", torch.get_num_threads(), flush=True)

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
print("warmup done | 并集 %.2f%%" % (100 * m.extra()["union_frac"]), flush=True)

rows = []
for b in range(N_BLOCKS):
    ms = run_block(STEPS)
    ex = m.extra()
    rows.append({"block": b, "ms": round(ms, 2), "union": ex["union_frac"],
                 "pair": ex["pair_rate"], "segments": ex["segments"]})
    print("[b%02d] %7.2f ms  并集 %.2f%%  率 %.3f%%  段数 %.0f"
          % (b, ms, 100 * ex["union_frac"], 100 * ex["pair_rate"], ex["segments"]), flush=True)

ms = np.array([r["ms"] for r in rows])
k = np.array([r["block"] for r in rows])
io.open("results/ftz_test.json", "w", encoding="utf-8").write(json.dumps(
    {"arm": ARM, "H": H, "threads": NTH, "flush_denormal": bool(ok), "rows": rows},
    indent=1, ensure_ascii=False))
print("\n%.1f -> %.1f ms (%+.0f%%)  CV %.1f%%  corr(block,ms) %+.3f"
      % (ms[0], ms[-1], 100 * (ms[-1] / ms[0] - 1),
         100 * ms.std(ddof=1) / ms.mean(), np.corrcoef(k, ms)[0, 1]))

# 直接检查 Adam 状态里的真 denormal
EPS = 1.1754944e-38
tot = 0
for v in opt.state.values():
    for name in ("exp_avg", "exp_avg_sq"):
        x = v.get(name)
        if x is None:
            continue
        a = x.abs()
        tot += int(((a < EPS) & (a > 0)).sum())
print("Adam 状态里剩余的真 denormal:", tot)
print("FTZ_TEST_OK")
