"""事件驱动更新的可行性微基准：gather-only-active-rows 到底能不能省墙钟？

背景（上一轮的教训）：用 `h @ (W * mask)` 实现稀疏是**假的**——PyTorch 仍做稠密 matmul，
墙钟不会快。真正可能省时间的是只对活跃行做 matmul：

    dense : h(B,H) @ W(H,H).T        -> B*H*H MACs
    event : h(B,H) @ W[idx](k,H).T   -> B*k*H MACs   (k = |活跃单元并集|)

代价是多一次 gather（W[idx]，k*H 次内存搬运）和一次 scatter。

本脚本测：不同 H、不同活跃比例下，event 相对 dense 的墙钟比。
若 event 在所有规模下都 ≥1，这条算法路线在 PyTorch/CPU 上不可行，要如实记录。
"""
import json
import os
import time

import numpy as np
import torch


def bench(fn, warmup=20, iters=80):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1000.0


def run(H, B, frac, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(H, H, generator=g) * (1.5 / H ** 0.5)
    h = torch.randn(B, H, generator=g).tanh()
    k = max(1, int(round(H * frac)))
    # 固定一组活跃索引（模拟"某步只有这些单元放电"）
    idx = torch.randperm(H, generator=g)[:k].sort().values

    Wk = W[idx]                     # gather 结果可复用的情况（乐观）
    def dense():
        return h @ W.T
    def event_gather_each():
        Wg = W[idx]                 # 每步都 gather（现实情况：idx 每步变）
        return h @ Wg.T
    def event_gather_pre():
        return h @ Wk.T             # 每步 gather 已摊掉（下界）

    td = bench(dense)
    te = bench(event_gather_each)
    tp = bench(event_gather_pre)
    return {"H": H, "B": B, "frac": frac, "k": k,
            "dense_ms": round(td, 4),
            "event_ms": round(te, 4),
            "event_pregather_ms": round(tp, 4),
            "speedup": round(td / te, 3),
            "speedup_pregather": round(td / tp, 3)}


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    rows = []
    print("%5s %4s %6s %5s %10s %10s %10s %8s %9s"
          % ("H", "B", "frac", "k", "dense_ms", "event_ms", "pregath_ms", "加速", "预gather"))
    for H in (128, 256, 512, 1024):
        for frac in (0.05, 0.10, 0.25):
            r = run(H, 64, frac)
            rows.append(r)
            print("%5d %4d %6.2f %5d %10.4f %10.4f %10.4f %8.2f %9.2f"
                  % (r["H"], r["B"], r["frac"], r["k"], r["dense_ms"],
                     r["event_ms"], r["event_pregather_ms"], r["speedup"],
                     r["speedup_pregather"]), flush=True)

    os.makedirs("results", exist_ok=True)
    json.dump({"note": "event-driven recurrent update: gather-only-active-rows vs dense matmul",
               "rows": rows}, open("results/micro_event.json", "w"), indent=1)

    sp = [r["speedup"] for r in rows]
    spp = [r["speedup_pregather"] for r in rows]
    print("\n=== 判定 ===")
    print("  含每步 gather：加速 %.2f~%.2f（>1 才算真省）" % (min(sp), max(sp)))
    print("  gather 已摊掉：加速 %.2f~%.2f（这是上界）" % (min(spp), max(spp)))
    if max(sp) <= 1.0:
        print("  → 现实实现不省时间：gather/scatter 开销吃掉收益。该路线需换实现（如自定义 kernel）。")
    elif max(spp) <= 1.0:
        print("  → 即使把 gather 摊掉也不省：matmul 太小，开销主导。")
    else:
        print("  → 有可用区间，见上表；应据最右两列决定架构参数。")
    print("wrote results/micro_event.json")
    print("MICRO_OK")


if __name__ == "__main__":
    main()
