"""第二种事件实现：按 (sample, unit) 对做 scatter-add，而不是按 unit 做 gather。

为什么必须换：
  按 unit 的 gather 取的是**整个 batch 的并集**。每样本放电率 p、batch B 时，
  并集比例 ≈ 1-(1-p)^B。B=64、p=8% 时并集约 99.5% —— 完全不稀疏，实测 event 反而慢 26%。

按 (sample, unit) 对的 scatter：
    u[b,:] += h[b,j] * W[:,j]   （只对活跃的 j）
    contrib = W.T[j_idx] * h[b_idx]        -> (P, H)
    u.index_add_(0, b_idx, contrib)
  其中 P = B * p * H。理论代价 ∝ P*H = B*p*H²，即 **与 p 成正比，与 batch 无关**。

本脚本测：不同 H、p、B 下 scatter 相对 dense 的墙钟比。
"""
import json
import os
import time

import torch


def bench(fn, warmup=15, iters=60):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1000.0


def run(H, B, p, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(H, H, generator=g) * (1.2 / H ** 0.5)
    h = torch.randn(B, H, generator=g)
    n_per = max(1, int(round(H * p)))
    # 每个样本 n_per 个活跃单元
    b_idx = torch.arange(B).repeat_interleave(n_per)
    j_idx = torch.cat([torch.randperm(H, generator=g)[:n_per] for _ in range(B)])
    P = b_idx.numel()

    hb = h[b_idx, j_idx]                      # (P,)
    Wt = W.t()

    def dense():
        return h @ W.t()

    def scatter_inline():
        cols = Wt[j_idx]                      # (P, H)  gather
        contrib = cols * hb.unsqueeze(1)
        u = torch.zeros(B, H)
        u.index_add_(0, b_idx, contrib)
        return u

    def scatter_prebuilt():
        cols = Wt[j_idx]                      # 预先建好（乐观下界）
        contrib = cols * hb.unsqueeze(1)
        u = torch.zeros(B, H)
        u.index_add_(0, b_idx, contrib)
        return u

    td = bench(dense)
    ts = bench(scatter_inline)
    return {"H": H, "B": B, "p": p, "P": P,
            "dense_ms": round(td, 4), "scatter_ms": round(ts, 4),
            "speedup": round(td / ts, 3),
            "mac_ratio": round(p, 4)}


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    rows = []
    print("%5s %4s %7s %6s %5s %10s %11s %8s"
          % ("H", "B", "p", "per", "P", "dense_ms", "scatter_ms", "加速"))
    for H in (128, 256, 512, 1024):
        for B in (16, 64):
            for p in (0.02, 0.05, 0.10, 0.25):
                r = run(H, B, p)
                rows.append(r)
                print("%5d %4d %7.2f %6d %5d %10.4f %11.4f %8.2f"
                      % (r["H"], r["B"], r["p"], max(1, int(H * p)), r["P"],
                         r["dense_ms"], r["scatter_ms"], r["speedup"]), flush=True)

    os.makedirs("results", exist_ok=True)
    json.dump({"note": "per-(sample,unit) scatter-add event update vs dense matmul",
               "rows": rows}, open("results/micro_scatter.json", "w"), indent=1)

    print("\n=== 判定（看 speedup>1 的区间）===")
    good = [r for r in rows if r["speedup"] > 1.0]
    print("  共 %d/%d 格 >1" % (len(good), len(rows)))
    for H in (128, 256, 512, 1024):
        sub = [r for r in rows if r["H"] == H]
        best = max(sub, key=lambda r: r["speedup"])
        print("  H=%4d 最佳 p=%.2f -> %.2f×" % (H, best["p"], best["speedup"]))
    print("wrote results/micro_scatter.json")
    print("MICRO2_OK")


if __name__ == "__main__":
    main()
