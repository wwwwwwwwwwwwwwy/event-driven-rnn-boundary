"""§4j 三问一次答：16 块 ABBA（dense vs eventh），每块记 ms / RSS / 并集 / 连续段数。

要区分三件事：
1. dense 是否也逐块恶化  -> 若是，机器状态；若否，eventh 特有
2. RSS 是否单调涨         -> 分配器碎片
3. 连续段数是否单调涨     -> gather 索引分散度
"""
import gc, io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

try:
    import psutil
    _proc = psutil.Process()
    def rss_mb():
        return _proc.memory_info().rss / 1e6
except ImportError:
    def rss_mb():
        return float("nan")

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
FTZ = os.environ.get("FTZ", "0") == "1"
if FTZ:
    print("set_flush_denormal ->", torch.set_flush_denormal(True), flush=True)
H = int(os.environ.get("H", "2048"))
BATCH = int(os.environ.get("BATCH", "64"))
STEPS = int(os.environ.get("STEPS_PER_BLOCK", "120"))
N_BLOCKS = int(os.environ.get("N_BLOCKS", "16"))
ARM = os.environ.get("EVENT_ARM", "eventh@0.002")
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()


def build(arch, lr, seed=0):
    torch.manual_seed(seed)
    # 只有 eventt 有 record 形参；eventh 没有，它的并集在本脚本里无法测量。
    # 未开 record 时 extra() 回落到基类默认值 1.0——那不是"100% 并集"，是"没测"。
    kw = {"record": True} if arch.startswith("eventt") else {}
    m, _ = models2.build(arch, task.n_in, H, **kw)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    return m, head, opt


arms = {"dense": build("dense", 1e-4), ARM: build(ARM, 5e-4)}
rng = np.random.default_rng(1234)


def run_block(m, head, opt, steps):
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


for name, (m, head, opt) in arms.items():
    run_block(m, head, opt, 20)
_m0 = arms[ARM][0]
_rec0 = bool(getattr(_m0, "record", False))
print("warmup done | 并集 %s | record=%s | RSS %.0f MB"
      % (("%.2f%%" % (100 * _m0.extra()["union_frac"])) if _rec0 else "n/a",
         _rec0, rss_mb()), flush=True)

order = ["dense", ARM]
rows = []
for b in range(N_BLOCKS):
    for name in (order if b % 2 == 0 else order[::-1]):
        m, head, opt = arms[name]
        r0 = rss_mb()
        ms = run_block(m, head, opt, STEPS)
        r1 = rss_mb()
        ex = m.extra() if hasattr(m, "extra") else {}
        rec = bool(getattr(m, "record", False))
        # 未 record 时 extra() 返回基类默认 1.0，写进 json 会被误读成"并集 100%"。
        rows.append({"block": b, "arm": name, "ms": round(ms, 2),
                     "rss": round(r1, 1), "rss_delta": round(r1 - r0, 2),
                     "record": rec,
                     "union": (ex.get("union_frac") if rec else None),
                     "pair": (ex.get("pair_rate") if rec else None),
                     "segments": ex.get("segments"),
                     "absmin": ex.get("absmin"), "absmax": ex.get("absmax"),
                     "denorm": ex.get("denorm")})
        print("[b%02d %-14s] %7.2f ms  并集 %6s  率 %7s  段数 %5s  absmin %9s  denorm %6s  RSS %.0f MB"
              % (b, name, ms,
                 ("%.2f%%" % (100 * ex["union_frac"])) if rec else "n/a",
                 ("%.3f%%" % (100 * ex["pair_rate"])) if rec else "n/a",
                 ("%.0f" % ex["segments"]) if ex.get("segments") else "—",
                 ("%.2e" % ex["absmin"]) if ex.get("absmin") else "—",
                 ("%.1f" % ex["denorm"]) if ex.get("denorm") is not None else "—",
                 r1), flush=True)

_us = [r["union"] for r in rows if r.get("record") and r.get("union") is not None]
_union_mean = round(float(np.mean(_us)), 5) if _us else None
io.open(os.environ.get("OUT_JSON", "results/abba16.json"), "w", encoding="utf-8").write(
    json.dumps({"H": H, "batch": BATCH, "steps": STEPS, "n_blocks": N_BLOCKS,
                "arm": ARM, "ftz": FTZ, "union_mean": _union_mean,
                "union_measured": _union_mean is not None, "rows": rows},
               indent=1, ensure_ascii=False))

for name in order:
    sub = [r for r in rows if r["arm"] == name]
    ms = np.array([r["ms"] for r in sub])
    k = np.array([r["block"] for r in sub])
    print("\n%-14s %.1f -> %.1f ms (%+.0f%%)  CV %.1f%%  corr(block,ms) %+.3f"
          % (name, ms[0], ms[-1], 100 * (ms[-1] / ms[0] - 1),
             100 * ms.std(ddof=1) / ms.mean(), np.corrcoef(k, ms)[0, 1]))

ev = [r for r in rows if r["arm"] == ARM]
if ev and ev[0]["segments"]:
    seg = np.array([r["segments"] for r in ev])
    ms = np.array([r["ms"] for r in ev])
    rs = np.array([r["rss"] for r in ev])
    k = np.array([r["block"] for r in ev])
    print("eventh 段数 %.1f -> %.1f   corr(block,seg) %+.3f  corr(ms,seg) %+.3f"
          % (seg[0], seg[-1], np.corrcoef(k, seg)[0, 1], np.corrcoef(ms, seg)[0, 1]))
    print("eventh RSS  %.0f -> %.0f MB  corr(block,rss) %+.3f"
          % (rs[0], rs[-1], np.corrcoef(k, rs)[0, 1]))
print("ABBA16_OK")
