"""进程内累积到底是什么：把 RSS 和 ms 一起记。

上一轮发现：冻结权重 + K=0（完全不发火）跑 600 步，耗时仍涨 64%。
那就只剩进程级原因。这里同时记录 RSS 与 ms，并加一条稠密臂做对照。
"""
import ctypes, ctypes.wintypes as wt
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, B, BLOCKS, STEPS = 4096, 64, 6, 100
torch.set_num_threads(int(os.environ.get("THREADS", "10")))
task = tasks2.get("mqar4")

class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

def rss_mb():
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                             ctypes.byref(c), c.cb)
    return c.WorkingSetSize / 1048576.0

def run_arm(arch, zforce=None, lr=0.0):
    torch.manual_seed(1)
    m, _ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(1235)
    for _ in range(100):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
    if zforce is not None and hasattr(m, "z"):
        m.z.fill_(zforce); m.eta = 0.0
    trace = []
    for b in range(BLOCKS):
        ts = []
        for _ in range(STEPS):
            xb, yb = task.make_batch(B, rng)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            lossf(lg[:, 0], yb[:, 0]).backward()
            torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            ts.append((time.perf_counter() - t0) * 1000)
        k = getattr(m, "last_frac", 1.0) * H
        row = {"block": b, "ms": round(float(np.mean(ts)), 1),
               "K": round(float(k), 0), "rss_mb": round(rss_mb(), 1)}
        trace.append(row)
        print("[%-8s blk %d] %6.1f ms  K=%4.0f  RSS=%7.1f MB"
              % (arch, b, row["ms"], row["K"], row["rss_mb"]), flush=True)
    return trace

out = {}
for arch, zf in (("dense", None), ("eventn@0.002", 9.0)):
    out[arch] = run_arm(arch, zforce=zf)
    t = out[arch]
    print("  → %s: %.1f → %.1f ms (%+.0f%%), RSS %.1f → %.1f MB\n"
          % (arch, t[0]["ms"], t[-1]["ms"], 100 * (t[-1]["ms"] / t[0]["ms"] - 1),
             t[0]["rss_mb"], t[-1]["rss_mb"]), flush=True)

io.open("results/drift_mem.json", "w", encoding="utf-8").write(json.dumps(out, indent=1))
print("MEM_OK")
