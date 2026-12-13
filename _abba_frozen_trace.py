"""冻结 z 的跑里，逐块记录并集与放电率——看 1.27→0.86 到底是不是并集漂移。"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H = int(os.environ.get("H", "4096"))
SEED = int(os.environ.get("SEED", "0"))
N_BLOCKS = int(os.environ.get("N_BLOCKS", "8"))
STEPS = int(os.environ.get("STEPS_PER_BLOCK", "80"))
WARM = int(os.environ.get("WARM", "600"))
OUT = os.environ.get("OUT_JSON", "results/abba_frozen_trace.json")
BATCH = 64

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
task = tasks2.get("mqar4")

def build(arch, lr, seed):
    torch.manual_seed(seed)
    m, _ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    return m, head, opt

def run(m, head, opt, rng, n):
    lossf = nn.CrossEntropyLoss()
    t0 = time.perf_counter()
    for _ in range(n):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
    return (time.perf_counter() - t0) / n * 1000

dense = build("dense", 1e-4, SEED)
ev = build("eventn@0.002", 5e-4, SEED)
rng = np.random.default_rng(1234 + SEED)
run(ev[0], ev[1], ev[2], rng, WARM)
ev[0].eta = 0.0
print("warm %d 步后 z=%.3f 冻结" % (WARM, float(ev[0].z)), flush=True)

trace = []
for b in range(N_BLOCKS):
    seq = ["dense", "event"] if b % 2 == 0 else ["event", "dense"]
    row = {"block": b}
    for name in seq:
        m, h, o = (dense if name == "dense" else ev)
        ms = run(m, h, o, rng, STEPS)
        ex = m.extra() if hasattr(m, "extra") else {}
        row[name + "_ms"] = round(ms, 2)
        row[name + "_union"] = ex.get("union_frac")
        row[name + "_pair"] = ex.get("pair_rate")
    row["ratio"] = round(row["dense_ms"] / row["event_ms"], 3)
    trace.append(row)
    print("[block %d] dense %.1f | event %.1f  ratio %.3f | event 并集 %.2f%% 率 %.3f%%"
          % (b, row["dense_ms"], row["event_ms"], row["ratio"],
             100 * (row["event_union"] or 0), 100 * (row["event_pair"] or 0)), flush=True)

io.open(OUT, "w", encoding="utf-8").write(json.dumps(trace, indent=1))
rs = [r["ratio"] for r in trace]
print("\nratio: %s  mean %.3f" % (" ".join("%.2f" % x for x in rs), float(np.mean(rs))))
print("TRACE_OK")
