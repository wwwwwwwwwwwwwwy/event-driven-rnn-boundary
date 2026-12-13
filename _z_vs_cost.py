"""定位：固定权重、只改 z，看耗时怎么随并集变；同时记录每步的活跃列数分布。

若「列少反而慢」，则成本不是列数的线性函数——检查是否由「每步列数的方差」造成
（成本对 K 凸，方差大 → 均值高）。
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, B = 4096, 64
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
task = tasks2.get("mqar4")
WARM = int(os.environ.get("WARM", "200"))

torch.manual_seed(1)
m, _ = models2.build("eventn@0.002", task.n_in, H)
head = nn.Linear(H, task.n_classes)
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
lossf = nn.CrossEntropyLoss()
rng = np.random.default_rng(1235)

# 热身：让权重进入真实训练态（z 跟着控制器走）
for _ in range(WARM):
    xb, yb = task.make_batch(B, rng)
    opt.zero_grad(set_to_none=True)
    o = m(xb)
    lg = head(torch.stack([o[t] for t in task.out_steps], 1))
    lossf(lg[:, 0], yb[:, 0]).backward()
    torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
    opt.step()
print("热身 %d 步后 z=%.2f（并集 %.2f%%）" % (WARM, float(m.z), 100 * m.extra()["union_frac"]), flush=True)

m.eta = 0.0   # 之后不再改 z

# 逐步计时 + 每步活跃列数
def probe(z, steps=30):
    m.z.fill_(z)
    ks, times = [], []
    for i in range(steps):
        xb, yb = task.make_batch(B, rng)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        times.append((time.perf_counter() - t0) * 1000)
        ks.append(int(m.last_frac * H))     # 最后一步的活跃列数
    return np.array(ks, float), np.array(times, float)

print("\n%-6s %8s %8s %8s %10s %10s" % ("z", "列数均值", "列数sd", "列数max", "ms/step", "ms/列"))
res = []
for z in (2.5, 3.5, 4.5, 5.5, 6.35, 7.5):
    ks, ts = probe(z)
    row = {"z": z, "k_mean": ks.mean(), "k_sd": ks.std(ddof=1), "k_max": ks.max(),
           "ms": ts.mean(), "ms_per_col": ts.mean() / max(ks.mean(), 1)}
    res.append(row)
    print("%-6.2f %8.1f %8.1f %8.0f %10.1f %10.4f"
          % (z, ks.mean(), ks.std(ddof=1), ks.max(), ts.mean(), ts.mean() / max(ks.mean(), 1)),
          flush=True)

json.dump([{k: (round(float(v), 4) if not isinstance(v, int) else v) for k, v in r.items()} for r in res],
          io.open("results/z_vs_cost.json", "w", encoding="utf-8"), indent=1)
print("\n若 ms 随 z 上升而 k_mean 下降 → 成本与列数反向，需看 sd/max")
print("ZCOST2_OK")
