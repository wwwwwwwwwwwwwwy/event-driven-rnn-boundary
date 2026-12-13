"""修 §4m 的方法学缺陷：ms 与 acc 必须来自同一次运行、同一个宽度。

H=2048，每档 2 seeds：训练 300 步 -> 评测 acc -> 回到 train 测 3 块 x 100 步。
这样 Pareto 前沿是真的（不再混用 H=1024 的 acc 与 H=2048 的 ms）。
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
torch.set_flush_denormal(True)
H = int(os.environ.get("H", "2048"))
BATCH, WARM, STEPS, N_BLOCKS = 64, 300, 100, 3
FS = [0.0005, 0.001, 0.002, 0.005]
SEEDS = int(os.environ.get("SEEDS", "2"))
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
PATH = "results/pareto_same_width.json"


def one(f, seed):
    arch = "eventt@%g" % f
    torch.manual_seed(seed)
    m, _ = models2.build(arch, task.n_in, H, record=False)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
    rng = np.random.default_rng(1234 + seed)

    def step():
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()

    for _ in range(WARM):
        step()
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    m.train()
    ms = []
    for _ in range(N_BLOCKS):
        t0 = time.perf_counter()
        for _ in range(STEPS):
            step()
        ms.append((time.perf_counter() - t0) / STEPS * 1000)
    return {"f": f, "seed": seed, "arch": arch, "acc": round(acc, 4),
            "ms": round(float(np.mean(ms)), 2),
            "ms_sd": round(float(np.std(ms, ddof=1)), 2)}


_raw = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else None
out = _raw["rows"] if isinstance(_raw, dict) else (_raw or [])
have = {(r["f"], r["seed"]) for r in out}
for f in FS:
    for seed in range(SEEDS):
        if (f, seed) in have:
            continue
        r = one(f, seed)
        out.append(r)
        io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
        print("  f=%-8g seed%d  acc %.3f  %.2f ms" % (f, seed, r["acc"], r["ms"]), flush=True)

# dense 参考（同协议）
torch.manual_seed(0)
md, _ = models2.build("dense", task.n_in, H)
hd = nn.Linear(H, task.n_classes)
od = torch.optim.Adam(list(md.parameters()) + list(hd.parameters()), lr=1e-4)
rngd = np.random.default_rng(1234)


def dstep():
    xb, yb = task.make_batch(BATCH, rngd)
    od.zero_grad(set_to_none=True)
    o = md(xb)
    lg = hd(torch.stack([o[t] for t in task.out_steps], 1))
    lossf(lg[:, 0], yb[:, 0]).backward()
    torch.nn.utils.clip_grad_norm_(list(md.parameters()) + list(hd.parameters()), 1.0)
    od.step()


for _ in range(WARM):
    dstep()
dms = []
for _ in range(N_BLOCKS):
    t0 = time.perf_counter()
    for _ in range(STEPS):
        dstep()
    dms.append((time.perf_counter() - t0) / STEPS * 1000)
dref = float(np.mean(dms))
print("\ndense 参考 %.2f ms" % dref)

print("%-10s %-14s %-10s" % ("f", "acc", "比值"))
for f in FS:
    rs = [r for r in out if r["f"] == f]
    if not rs:
        continue
    print("%-10g %.3f±%.3f   %.3f"
          % (f, np.mean([r["acc"] for r in rs]), np.std([r["acc"] for r in rs], ddof=1),
             dref / np.mean([r["ms"] for r in rs])))

json.dump({"H": H, "dense_ms": round(dref, 2), "rows": out},
          io.open(PATH, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("PARETO_OK")
