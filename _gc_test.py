"""§4i 假设：H=2048 的块 6~7 变慢是 Python 循环 GC 触发的。

eventh 每步创建 linspace/bucketize/bincount/cumsum/nonzero 等临时对象，
比 dense 多；长循环累积到 gen2 阈值就会触发一次全堆扫描。

设计：只跑 eventh（H=2048，8 块 x 120 步），GC on / off 逐块交替（ABBA），
并记录每块的 gen0/gen1/gen2 回收次数。若关掉 GC 后慢化消失，假设成立。
"""
import gc, io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
H, BATCH, STEPS, N_BLOCKS = 2048, 64, 120, 8
ARM = "eventh@0.002"
task = tasks2.get("mqar4")

torch.manual_seed(0)
m, _ = models2.build(ARM, task.n_in, H)
head = nn.Linear(H, task.n_classes)
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
rng = np.random.default_rng(1234)
lossf = nn.CrossEntropyLoss()


def run_block(steps, collect_gc=False):
    t0 = time.perf_counter()
    gc_marks = []
    for _ in range(steps):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        if collect_gc:
            gc_marks.append(tuple(s["collections"] for s in gc.get_stats()))
    return (time.perf_counter() - t0) / steps * 1000, gc_marks


# warmup
run_block(20)
print("warmup done | 并集 %.2f%%" % (100 * m.extra()["union_frac"]), flush=True)

rows = []
for b in range(N_BLOCKS):
    conds = ["on", "off"] if b % 2 == 0 else ["off", "on"]
    for cond in conds:
        if cond == "on":
            gc.enable()
        else:
            gc.disable()
        before = tuple(s["collections"] for s in gc.get_stats())
        ms, marks = run_block(STEPS, collect_gc=(cond == "on"))
        after = tuple(s["collections"] for s in gc.get_stats())
        d = [a - b0 for a, b0 in zip(after, before)]
        ex = m.extra()
        rows.append({"block": b, "gc": cond, "ms": round(ms, 2),
                     "union": ex["union_frac"], "pair": ex["pair_rate"],
                     "gen0": d[0], "gen1": d[1], "gen2": d[2]})
        print("[block %2d gc=%-3s] %7.2f ms  并集 %.2f%%  率 %.3f%%  gen0 %d gen1 %d gen2 %d"
              % (b, cond, ms, 100 * ex["union_frac"], 100 * ex["pair_rate"], d[0], d[1], d[2]),
              flush=True)

gc.enable()
io.open("results/gc_test.json", "w", encoding="utf-8").write(
    json.dumps({"arm": ARM, "H": H, "batch": BATCH, "steps": STEPS, "rows": rows},
               indent=1, ensure_ascii=False))

on = [r["ms"] for r in rows if r["gc"] == "on"]
off = [r["ms"] for r in rows if r["gc"] == "off"]
print("\ngc=on   %.1f ± %.1f ms  (n=%d)" % (np.mean(on), np.std(on, ddof=1), len(on)))
print("gc=off  %.1f ± %.1f ms  (n=%d)" % (np.mean(off), np.std(off, ddof=1), len(off)))
print("CV: on %.1f%%  off %.1f%%"
      % (100 * np.std(on, ddof=1) / np.mean(on), 100 * np.std(off, ddof=1) / np.mean(off)))
print("gen2 总回收次数:", sum(r["gen2"] for r in rows))
print("GC_TEST_OK")
