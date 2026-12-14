"""手写 numpy 版 eventc 前向，验证 PyTorch 的 fork-join 是否可绕开。

必须在 import numpy 之前把 BLAS 线程钉成 1，否则 numpy 自己也会 fork-join，
对比就不公平。同时用 threadpoolctl（若可用）再确认一次。
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import io
import json
import time
import numpy as np
import torch
import torch.nn as nn

try:
    from threadpoolctl import threadpool_info
    _TP = threadpool_info()
except Exception:
    _TP = []

import models2, tasks2

B, T, H, K = 64, 11, 1024, 16
STEPS = 60
task = tasks2.get("mqar4")
rng = np.random.default_rng(1234)
xb_np, _ = task.make_batch(B, rng)
xb_np = np.asarray(xb_np, dtype=np.float32)

print("BLAS 线程池:", [(t.get("internal_api"), t.get("num_threads")) for t in _TP] or "n/a")

# ---------- PyTorch 版 ----------
torch.set_flush_denormal(True)
torch.set_num_threads(1)
m, _ = models2.build("eventc@%d" % K, task.n_in, H)
m.eval()
xb_t = torch.from_numpy(xb_np)

with torch.no_grad():
    for _ in range(5):
        m(xb_t)
    ts = []
    for _ in range(STEPS):
        t0 = time.perf_counter()
        m(xb_t)
        ts.append((time.perf_counter() - t0) * 1000)
torch_ms = float(np.median(ts))
print("PyTorch eventc 前向（1 线程）: %.2f ms" % torch_ms)

# ---------- numpy 版 ----------
W_in_w = m.W_in.weight.detach().numpy().astype(np.float32).T.copy()   # (n_in, H)
W_in_b = m.W_in.bias.detach().numpy().astype(np.float32)
W = m.W.detach().numpy().astype(np.float32)                          # (H, H)
lam = float(m.lam)
blk = H // K


def np_forward(x):
    Bn, Tn, _ = x.shape
    u = np.zeros((Bn, H), dtype=np.float32)
    h = np.zeros((Bn, H), dtype=np.float32)
    out = []
    for t in range(Tn):
        lo = (t % K) * blk
        hi = lo + blk
        u = lam * u + (x[:, t] @ W_in_w + W_in_b)
        u += h[:, lo:hi] @ W[:, lo:hi].T
        new = np.tanh(u)
        h = np.concatenate([h[:, :lo], new[:, lo:hi], h[:, hi:]], axis=1)
        out.append(h)
    return out


for _ in range(5):
    np_forward(xb_np)
ts = []
for _ in range(STEPS):
    t0 = time.perf_counter()
    np_forward(xb_np)
    ts.append((time.perf_counter() - t0) * 1000)
np_ms = float(np.median(ts))
print("numpy   eventc 前向（BLAS 1 线程）: %.2f ms" % np_ms)

# 数值一致性（最后一帧）
with torch.no_grad():
    o_t = m(xb_t)
ref = np_forward(xb_np)
mx = float(np.abs(o_t[-1].numpy() - ref[-1]).max())
print("max|torch - numpy| = %.3e" % mx)
print("numpy / torch = %.3f" % (np_ms / torch_ms))

# ---------- 同样的 10 线程 PyTorch，作参照 ----------
torch.set_num_threads(10)
with torch.no_grad():
    for _ in range(5):
        m(xb_t)
    ts = []
    for _ in range(STEPS):
        t0 = time.perf_counter()
        m(xb_t)
        ts.append((time.perf_counter() - t0) * 1000)
torch10 = float(np.median(ts))
print("PyTorch eventc 前向（10 线程）: %.2f ms" % torch10)

io.open("results/numpy_kernel.json", "w", encoding="utf-8").write(json.dumps(
    {"B": B, "T": T, "H": H, "K": K, "steps": STEPS,
     "torch_1thread_ms": round(torch_ms, 3),
     "torch_10thread_ms": round(torch10, 3),
     "numpy_ms": round(np_ms, 3),
     "max_abs_diff": mx,
     "ratio_np_over_torch1": round(np_ms / torch_ms, 3),
     "blas": [(t.get("internal_api"), t.get("num_threads")) for t in _TP]},
    indent=1, ensure_ascii=False))
print("\nNUMPY_OK -> results/numpy_kernel.json")
