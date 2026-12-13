"""§4i 假设二：H=2048 的逐块恶化来自分配器碎片（RSS 单调增长）。

GC 已被否（gc on/off 无差别、gen2 回收 0 次）。
新证据需求：每块记录 RSS。若 RSS 单调涨而并集无趋势，就是堆碎片/泄漏。
同时跑 16 块而不是 8 块——若恶化持续，说明是累积效应而不是「后两块」。
"""
import ctypes
import ctypes.wintypes as wt
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2


class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def rss_mb():
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / 1e6


torch.set_num_threads(int(os.environ.get("THREADS", "10")))
H, BATCH, STEPS, N_BLOCKS = 2048, 64, 120, 16
ARM = os.environ.get("EVENT_ARM", "eventh@0.002")
task = tasks2.get("mqar4")

torch.manual_seed(0)
m, _ = models2.build(ARM, task.n_in, H)
head = nn.Linear(H, task.n_classes)
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
rng = np.random.default_rng(1234)
lossf = nn.CrossEntropyLoss()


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
r0 = rss_mb()
print("warmup done | 并集 %.2f%% | RSS %.0f MB" % (100 * m.extra()["union_frac"], r0), flush=True)

rows = []
for b in range(N_BLOCKS):
    before = rss_mb()
    ms = run_block(STEPS)
    after = rss_mb()
    ex = m.extra()
    rows.append({"block": b, "ms": round(ms, 2), "union": ex["union_frac"],
                 "pair": ex["pair_rate"], "rss_before": round(before, 1),
                 "rss_after": round(after, 1)})
    print("[block %2d] %7.2f ms  并集 %.2f%%  率 %.3f%%  RSS %.0f -> %.0f MB"
          % (b, ms, 100 * ex["union_frac"], 100 * ex["pair_rate"], before, after), flush=True)

io.open("results/mem_test.json", "w", encoding="utf-8").write(
    json.dumps({"arm": ARM, "H": H, "batch": BATCH, "steps": STEPS,
                "rss_warmup": round(r0, 1), "rows": rows}, indent=1, ensure_ascii=False))

ms = np.array([r["ms"] for r in rows])
rss = np.array([r["rss_after"] for r in rows])
un = np.array([r["union"] for r in rows])
k = np.arange(len(ms))
print("\n耗时 %.1f -> %.1f ms（%.0f%%），CV %.1f%%"
      % (ms[0], ms[-1], 100 * (ms[-1] / ms[0] - 1), 100 * ms.std(ddof=1) / ms.mean()))
print("RSS  %.0f -> %.0f MB（+%.0f MB）" % (rss[0], rss[-1], rss[-1] - rss[0]))
print("并集 %.2f%% -> %.2f%%（无趋势判断用相关）" % (100 * un[0], 100 * un[-1]))
print("corr(block, ms)  = %.3f" % np.corrcoef(k, ms)[0, 1])
print("corr(block, rss) = %.3f" % np.corrcoef(k, rss)[0, 1])
print("corr(ms, rss)    = %.3f" % np.corrcoef(ms, rss)[0, 1])
print("corr(ms, union)  = %.3f" % np.corrcoef(ms, un)[0, 1])
print("MEM_TEST_OK")
