"""判定实验：耗时随训练上涨，是「进程状态」还是「学出来的权重」？

两组各跑 600 步，只有一件事不同：
  frozen : lr=0，权重完全不动（z 也冻结）
  train  : lr=5e-4，正常训练（z 冻结）
每 100 步记录窗口内的 ms/step 与列数分布。
若 frozen 也涨 → 进程状态；若只有 train 涨 → 权重/放电模式。
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, B, BLOCKS, STEPS = 4096, 64, 6, 100
WARM = int(os.environ.get("WARM", "200"))
MODE = os.environ.get("MODE", "frozen")
torch.set_num_threads(int(os.environ.get("THREADS", "10")))
task = tasks2.get("mqar4")
OUT = "results/drift_%s_w%d%s.json" % (MODE, WARM, ("_z" + os.environ.get("Z_FORCE", "")) if os.environ.get("Z_FORCE") else "")

torch.manual_seed(1)
m, _ = models2.build("eventn@0.002", task.n_in, H)
head = nn.Linear(H, task.n_classes)
LR = 0.0 if MODE == "frozen" else 5e-4
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=LR)
lossf = nn.CrossEntropyLoss()
rng = np.random.default_rng(1235)

for _ in range(WARM):
    xb, yb = task.make_batch(B, rng)
    opt.zero_grad(set_to_none=True)
    o = m(xb)
    lg = head(torch.stack([o[t] for t in task.out_steps], 1))
    lossf(lg[:, 0], yb[:, 0]).backward()
    torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
    opt.step()

m.eta = 0.0
ZF = os.environ.get("Z_FORCE")
if ZF:
    m.z.fill_(float(ZF))
z0 = float(m.z)
print("MODE=%s  warm %d 步后 z=%.2f 并集 %.2f%%" % (MODE, WARM, z0, 100 * m.extra()["union_frac"]), flush=True)

trace = []
for b in range(BLOCKS):
    ks, ts = [], []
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
        ks.append(m.last_frac * H)
    row = {"block": b, "ms": round(float(np.mean(ts)), 1),
           "k_mean": round(float(np.mean(ks)), 1),
           "k_sd": round(float(np.std(ks, ddof=1)), 1),
           "k_max": round(float(np.max(ks)), 0)}
    trace.append(row)
    print("[%s blk %d] %.1f ms/step  K=%.0f±%.0f (max %.0f)"
          % (MODE, b, row["ms"], row["k_mean"], row["k_sd"], row["k_max"]), flush=True)

io.open(OUT, "w", encoding="utf-8").write(json.dumps({"mode": MODE, "z": z0, "trace": trace}, indent=1))
first, last = trace[0]["ms"], trace[-1]["ms"]
print("\n%s: 首块 %.1f → 末块 %.1f  (%+.0f%%)" % (MODE, first, last, 100 * (last / first - 1)))
print("DRIFT_OK")
