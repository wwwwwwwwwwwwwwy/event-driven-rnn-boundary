"""直接回答「成本与稀疏度非单调」：扫 f_target，测端到端每步耗时。

与 §4e 的区别：那里固定权重只扫 z（不看训练），这里是完整训练循环、每个 f 独立训。
首尾各测一次 dense，确认机器没漂。全程 FTZ。
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
OK = torch.set_flush_denormal(True)
print("set_flush_denormal ->", OK, flush=True)

H = int(os.environ.get("H", "2048"))
BATCH, STEPS, N_BLOCKS = 64, 100, 3
FS = [0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]
TASK = os.environ.get("TASK", "mqar4")
task = tasks2.get(TASK)
lossf = nn.CrossEntropyLoss()


def build(arch, lr, seed=0):
    torch.manual_seed(seed)
    kw = {"record": True} if arch.startswith("eventt") else {}
    m, _ = models2.build(arch, task.n_in, H, **kw)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    return m, head, opt


def run_block(m, head, opt, rng, steps):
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


rng = np.random.default_rng(1234)


def measure_dense(tag):
    m, head, opt = build("dense", 1e-4)
    for _ in range(20):
        run_block(m, head, opt, rng, 5)
    v = [run_block(m, head, opt, rng, STEPS) for _ in range(N_BLOCKS)]
    print("dense(%s) %.1f ± %.1f" % (tag, np.mean(v), np.std(v, ddof=1)), flush=True)
    return v


dense_head = measure_dense("before")
rows = []
for f in FS:
    arch = "eventt@%g" % f
    m, head, opt = build(arch, 5e-4)
    for _ in range(20):
        run_block(m, head, opt, rng, 5)
    ms = [run_block(m, head, opt, rng, STEPS) for _ in range(N_BLOCKS)]
    ex = m.extra()
    rows.append({"f": f, "arch": arch, "ms": round(float(np.mean(ms)), 2),
                 "ms_sd": round(float(np.std(ms, ddof=1)), 2),
                 "union": ex["union_frac"], "pair": ex["pair_rate"],
                 "z": ex["z"]})
    print("f=%-7g  %.2f ± %.2f ms  率 %.3f%%  (目标 %.1f%%)  z %.2f"
          % (f, np.mean(ms), np.std(ms, ddof=1), 100 * ex["pair_rate"],
             100 * f, ex["z"]), flush=True)

dense_tail = measure_dense("after")
io.open("results/f_sweep_%s_h%d.json" % (TASK, H), "w", encoding="utf-8").write(json.dumps(
    {"H": H, "task": TASK, "batch": BATCH, "steps": STEPS, "blocks": N_BLOCKS, "ftz": bool(OK),
     "dense_before": [round(x, 2) for x in dense_head],
     "dense_after": [round(x, 2) for x in dense_tail], "rows": rows},
    indent=1, ensure_ascii=False))

d = np.mean(dense_head + dense_tail)
print("\ndense 参考 %.2f ms" % d)
for r in rows:
    print("f=%-7g  %.2f ms  比值 %.3f" % (r["f"], r["ms"], d / r["ms"]))
best = min(rows, key=lambda r: r["ms"])
print("最省的一档: f=%g (%.2f ms)" % (best["f"], best["ms"]))
print("F_SWEEP_OK")
