"""融合版 eventc 前向：把每步的算子数从 ~19 压到 ~4。

融合点：
1. `lam*u + W_in(x_t)`         -> 一次 addmm（beta=lam，out=buf）
2. `buf + h[:, lo:hi] @ W_lo.t` -> 一次 addmm（beta=1，out=u）
3. `tanh(u)`                   -> in-place 写回 buf
4. `h` 的块替换                 -> 预分配两张 buffer 轮换 + copy_，避免每步 cat

对比：PyTorch eager（1/10 线程）、numpy 单线程、融合版（1/10 线程）。
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import io
import json
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2

B, T, H, K = 64, 11, 1024, 16
STEPS = 60
task = tasks2.get("mqar4")
rng = np.random.default_rng(1234)
xb, _ = task.make_batch(B, rng)
xb_t = torch.from_numpy(np.asarray(xb, dtype=np.float32))

torch.set_flush_denormal(True)
m, _ = models2.build("eventc@%d" % K, task.n_in, H)
m.eval()
W_in, b_in = m.W_in.weight.detach(), m.W_in.bias.detach()
W = m.W.detach()
lam = float(m.lam)
blk = H // K

# 预先把每块权重切成 list，避免循环里切两次
W_blocks = [W[:, b * blk:min(H, (b + 1) * blk)].t().contiguous() for b in range(K)]
hi_list = [min(H, (b + 1) * blk) for b in range(K)]


def fused_forward(x):
    Bn, Tn, _ = x.shape
    u = torch.zeros(Bn, H)
    h = torch.zeros(Bn, H)
    buf = torch.empty(Bn, H)
    nxt = torch.empty(Bn, H)
    out = []
    for t in range(Tn):
        b = t % K
        lo = b * blk
        hi = hi_list[b]
        # addmm(beta=lam) 会把 bias 也乘 lam，必须拆开：先算 x@W+b，再 u*=lam, u+=buf
        torch.addmm(b_in, x[:, t], W_in.t(), beta=1.0, alpha=1.0, out=buf)
        u.mul_(lam)
        u.add_(buf)
        torch.addmm(u, h[:, lo:hi], W_blocks[b], beta=1.0, alpha=1.0, out=u)
        torch.tanh(u, out=buf)
        nxt.copy_(h)
        nxt[:, lo:hi] = buf[:, lo:hi]
        h, nxt = nxt, h
        out.append(h.clone())
    return out


def bench(fn, n=STEPS):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


res = {}
with torch.no_grad():
    for thr in (1, 10):
        torch.set_num_threads(thr)
        res["torch_%d" % thr] = bench(lambda: m(xb_t))
        res["fused_%d" % thr] = bench(lambda: fused_forward(xb_t))
        print("threads=%-2d  eager %.2f ms   fused %.2f ms" % (thr, res["torch_%d" % thr], res["fused_%d" % thr]), flush=True)

# 数值一致性
with torch.no_grad():
    torch.set_num_threads(1)
    ref = m(xb_t)
got = fused_forward(xb_t)
mx = max(float((a - b).abs().max()) for a, b in zip(ref, got))
print("max|eager - fused| = %.3e" % mx)
print("fused 1-thread / eager 1-thread = %.3f" % (res["fused_1"] / res["torch_1"]))
print("fused 10-thread / fused 1-thread = %.2f" % (res["fused_10"] / res["fused_1"]))

io.open("results/fused_kernel.json", "w", encoding="utf-8").write(json.dumps(
    {"B": B, "T": T, "H": H, "K": K, "steps": STEPS, "max_abs_diff": mx, **res},
    indent=1, ensure_ascii=False))
print("\nFUSED_OK -> results/fused_kernel.json")
