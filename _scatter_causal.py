"""因果实验：同一列数、不同空间分布，gather 耗时差多少。

这决定「为什么并集 5% 有时快有时慢」——不是列数，是分散度。
"""
import io, json, os, time
import numpy as np, torch
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
task = tasks2.get("mqar4")
B = 64

res = []
for H in (1024, 4096):
    torch.manual_seed(0)
    m, _ = models2.build("dense", task.n_in, H)
    W = m.W.detach()          # (H,H)
    h = torch.randn(B, H)
    K = max(8, int(0.05 * H))  # 5% 的列数，三种分布都相同

    idxs = {
        "连续": torch.arange(K),
        "等距": (torch.arange(K) * (H // K)).clamp(max=H - 1),
        "随机": torch.randperm(H)[:K].sort().values,
    }
    print("H=%d  K=%d（都是 5%%）" % (H, K))
    for name, idx in idxs.items():
        def f():
            return h[:, idx] @ W[:, idx].t()
        for _ in range(3):
            f()
        t0 = time.perf_counter()
        for _ in range(20):
            f()
        ms = (time.perf_counter() - t0) / 20 * 1000
        # 平均间隔
        gaps = (idx[1:] - idx[:-1]).float()
        res.append({"H": H, "layout": name, "K": K, "ms": round(ms, 3),
                    "mean_gap": round(float(gaps.mean()), 1) if len(gaps) else 0.0})
        print("  %-4s  ms=%7.3f   平均间隔 %.1f 列" % (name, ms, res[-1]["mean_gap"]))

json.dump(res, io.open("results/scatter_causal.json", "w", encoding="utf-8"), indent=1)
print("\n同列数、不同分布的最大/最小耗时比：")
for H in (1024, 4096):
    r = [x for x in res if x["H"] == H]
    if r:
        lo = min(x["ms"] for x in r); hi = max(x["ms"] for x in r)
        print("  H=%d  %.2f×（%.3f → %.3f ms）" % (H, hi / lo, lo, hi))
print("SCATTER_CAUSAL_OK")
