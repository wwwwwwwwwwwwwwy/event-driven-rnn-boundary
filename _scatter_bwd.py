"""分散度到底影响多少：这次把**反向**也算进去。

前面只测了前向 gather（2.3×，~1 ms）。但 `W[:, idx]` 的反向是往 4096×4096 的梯度里
scatter-add，可能对列的空间分布远更敏感。
"""
import io, json, os, time
import numpy as np, torch

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
B, H = 64, 4096
res = []
for frac in (0.05, 0.10):
    K = max(8, int(frac * H))
    for name in ("连续", "等距", "随机"):
        if name == "连续":
            idx = torch.arange(K)
        elif name == "等距":
            idx = (torch.arange(K) * (H // K)).clamp(max=H - 1)
        else:
            g = torch.Generator().manual_seed(0)
            idx = torch.randperm(H, generator=g)[:K].sort().values

        h = torch.randn(B, H, requires_grad=True)
        W = torch.randn(H, H, requires_grad=True)

        def step():
            if h.grad is not None: h.grad = None
            if W.grad is not None: W.grad = None
            out = h[:, idx] @ W[:, idx].t()
            out.sum().backward()

        def fwd():
            with torch.no_grad():
                h[:, idx] @ W[:, idx].t()

        for _ in range(3):
            step()
        t0 = time.perf_counter()
        for _ in range(20):
            step()
        fwb = (time.perf_counter() - t0) / 20 * 1000

        for _ in range(3):
            fwd()
        t0 = time.perf_counter()
        for _ in range(20):
            fwd()
        f = (time.perf_counter() - t0) / 20 * 1000

        res.append({"frac": frac, "layout": name, "K": K,
                    "fwd_ms": round(f, 3), "fwd_bwd_ms": round(fwb, 3),
                    "bwd_ms": round(fwb - f, 3)})
        print("frac=%.0f%% K=%4d %-4s  前向 %7.3f   前向+反向 %8.3f   反向 %8.3f"
              % (100 * frac, K, name, f, fwb, fwb - f), flush=True)

json.dump(res, io.open("results/scatter_bwd.json", "w", encoding="utf-8"), indent=1)
print("\n同列数、不同分布的最大/最小比：")
for frac in (0.05, 0.10):
    r = [x for x in res if x["frac"] == frac]
    for k in ("fwd_ms", "fwd_bwd_ms", "bwd_ms"):
        lo = min(x[k] for x in r); hi = max(x[k] for x in r)
        print("  frac=%.0f%% %-11s %.2f×（%.2f → %.2f ms）" % (100 * frac, k, hi / lo, lo, hi))
print("SCATTER_BWD_OK")
