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
BATCH, STEPS, N_BLOCKS = 64, int(os.environ.get("STEPS", "100")), 3
FS = [float(x) for x in os.environ.get("FS", "0.0002,0.0005,0.001,0.002,0.005,0.01").split(",")]
SUFFIX = os.environ.get("SUFFIX", "")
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


def warm(m, head, opt):
    for _ in range(20):
        run_block(m, head, opt, rng, 5)


def measure(m, head, opt):
    return [run_block(m, head, opt, rng, STEPS) for _ in range(N_BLOCKS)]


# 每个 f 用 dense 前后夹住：中途被宿主拖慢时 dense 会自己涨，drift 一栏就能发现。
# 原版只在首尾各测一次 dense，中途退化会让所有比值变成「event 看起来更快」。
rows = []
for f in FS:
    arch = "eventt@%g" % f
    dm, dh, do = build("dense", 1e-4)
    warm(dm, dh, do)
    d_pre = measure(dm, dh, do)

    m, head, opt = build(arch, 5e-4)
    warm(m, head, opt)
    ms = measure(m, head, opt)

    d_post = measure(dm, dh, do)

    ex = m.extra()
    dref = float(np.mean(d_pre + d_post))
    drift = abs(float(np.mean(d_post)) / float(np.mean(d_pre)) - 1.0)
    valid = drift <= 0.10
    rows.append({"f": f, "arch": arch, "ms": round(float(np.mean(ms)), 2),
                 "ms_sd": round(float(np.std(ms, ddof=1)), 2),
                 "union": ex["union_frac"], "pair": ex["pair_rate"],
                 "z": ex["z"], "dense_ref": round(dref, 2),
                 "dense_pre": round(float(np.mean(d_pre)), 2),
                 "dense_post": round(float(np.mean(d_post)), 2),
                 "drift": round(drift, 4), "valid": bool(valid)})
    print("f=%-7g  %.2f +- %.2f ms  union %.3f%%  (target %.1f%%)  z %.2f  dense %.1f->%.1f (drift %.1f%%) %s"
          % (f, np.mean(ms), np.std(ms, ddof=1), 100 * ex["union_frac"],
             100 * f, ex["z"], np.mean(d_pre), np.mean(d_post),
             100 * drift, "OK" if valid else "INVALID"), flush=True)

# sandwich 只看相对漂移：如果某一段里 dense 整体慢 3.5 倍，前后都一样慢，drift 只有 4.6%，
# 仍会被判 OK，但 ratio 已经被放大 3.5 倍。补一条绝对判据。
if rows:
    _med_ref = float(np.median([r["dense_ref"] for r in rows]))
    for r in rows:
        if r["valid"] and _med_ref > 0 and r["dense_ref"] > 1.5 * _med_ref:
            r["valid"] = False
            r["invalid_reason"] = "dense_ref %.1f > 1.5x median %.1f" % (r["dense_ref"], _med_ref)
            print("f=%-7g dense ref %.1f is %.1fx the global median %.1f -> re-marked INVALID"
                  % (r["f"], r["dense_ref"], r["dense_ref"] / _med_ref, _med_ref), flush=True)
valid_rows = [r for r in rows if r["valid"]]
io.open("results/f_sweep_%s_h%d%s.json" % (TASK, H, SUFFIX), "w", encoding="utf-8").write(json.dumps(
    {"H": H, "task": TASK, "batch": BATCH, "steps": STEPS, "blocks": N_BLOCKS, "ftz": bool(OK),
     "protocol": "dense sandwich around each f; drift>10% marked invalid",
     "valid_rows": len(valid_rows), "rows": rows},
    indent=1, ensure_ascii=False))

print("")
print("valid rows %d / %d (drift >10%% excluded from ratios)" % (len(valid_rows), len(rows)))
if not valid_rows:
    print("F_SWEEP_DRIFT: every row was slowed by the host; no ratios produced")
    raise SystemExit(4)
for r in valid_rows:
    print("f=%-7g  %.2f ms  ratio %.3f  (dense ref %.1f)" % (r["f"], r["ms"], r["dense_ref"] / r["ms"], r["dense_ref"]))
best = min(valid_rows, key=lambda r: r["ms"])
print("cheapest: f=%g (%.2f ms, ratio %.3f)" % (best["f"], best["ms"], best["dense_ref"] / best["ms"]))
print("F_SWEEP_OK")
