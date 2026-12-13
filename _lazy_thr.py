"""对照：只省阈值（lazy_mode=thr）vs 完全惰性（full）。

判据：thr 模式若能把成本降 15%+ 而 acc 不掉，就是可用的近似。
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, models_lazy, tasks2

H, STEPS, LR, BATCH = 1024, 300, 5e-4, 64
SEEDS = int(os.environ.get("SEEDS", "3"))
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
torch.set_flush_denormal(True)
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
PATH = "results/lazy_thr.json"


def run(R, mode, seed):
    torch.manual_seed(seed)
    kw = {} if mode == "full" else {"lazy_mode": mode}
    m = models_lazy.EventLazyRNN(task.n_in, H, R=R, **kw)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=LR)
    rng = np.random.default_rng(7 + seed)
    t0 = time.perf_counter()
    for _ in range(STEPS):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
    train_ms = (time.perf_counter() - t0) / STEPS * 1000
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    return {"R": R, "mode": mode, "seed": seed, "acc": round(acc, 4),
            "train_ms": round(train_ms, 2)}


out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
have = {(r["R"], r["mode"], r["seed"]) for r in out}
CFG = [(1, "full"), (2, "thr"), (4, "thr"), (8, "thr")]
for R, mode in CFG:
    for seed in range(SEEDS):
        if (R, mode, seed) in have:
            continue
        r = run(R, mode, seed)
        out.append(r)
        io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
        print("  R=%d %-4s seed%d  acc %.3f  %.1f ms/步" % (R, mode, seed, r["acc"], r["train_ms"]), flush=True)

print("\n%-4s %-5s %-10s %-10s" % ("R", "mode", "acc", "ms/步"))
base_acc = base_ms = None
for R, mode in CFG:
    rs = [r for r in out if r["R"] == R and r["mode"] == mode]
    if not rs:
        continue
    a = np.mean([r["acc"] for r in rs])
    ms = np.mean([r["train_ms"] for r in rs])
    if base_acc is None:
        base_acc, base_ms = a, ms
    print("%-4d %-5s %.3f±%.3f  %.1f（%+.0f%%）"
          % (R, mode, a, np.std([r["acc"] for r in rs], ddof=1), ms, 100 * (ms / base_ms - 1)))
print("LAZY_THR_OK")
