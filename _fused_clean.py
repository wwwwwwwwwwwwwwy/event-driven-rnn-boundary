"""干净重测：不在进程级设 OMP_NUM_THREADS，numpy 的 BLAS 线程用 threadpoolctl 局部限制。

要回答三个问题：
1. PyTorch eager eventc 在 1 / 10 线程下到底多快（§4af 报的 99.34 ms 是否污染）
2. 融合版是否稳定快 14%
3. 融合后 10 线程有没有正常加速
"""
import io
import json
import time
import numpy as np
import torch
import models2, tasks2

try:
    from threadpoolctl import threadpool_limits
except Exception:
    threadpool_limits = None

B, T, H, K = 64, 11, 1024, 16
STEPS = 80
task = tasks2.get("mqar4")
rng = np.random.default_rng(1234)
xb, _ = task.make_batch(B, rng)
xb_np = np.asarray(xb, dtype=np.float32)
xb_t = torch.from_numpy(xb_np)

torch.set_flush_denormal(True)
m, _ = models2.build("eventc@%d" % K, task.n_in, H)
m.eval()
W_in, b_in = m.W_in.weight.detach(), m.W_in.bias.detach()
W = m.W.detach()
lam = float(m.lam)
blk = H // K
W_blocks = [W[:, b * blk:min(H, (b + 1) * blk)].t().contiguous() for b in range(K)]
hi_list = [min(H, (b + 1) * blk) for b in range(K)]
W_in_np = W_in.numpy().T.copy()
b_in_np = b_in.numpy()
W_np = W.numpy()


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


def np_forward(x):
    Bn, Tn, _ = x.shape
    u = np.zeros((Bn, H), dtype=np.float32)
    h = np.zeros((Bn, H), dtype=np.float32)
    out = []
    for t in range(Tn):
        b = t % K
        lo = b * blk
        hi = hi_list[b]
        u = lam * u + (x[:, t] @ W_in_np + b_in_np)
        u += h[:, lo:hi] @ W_np[:, lo:hi].T
        new = np.tanh(u)
        h = np.concatenate([h[:, :lo], new[:, lo:hi], h[:, hi:]], axis=1)
        out.append(h)
    return out


def bench(fn, n=STEPS):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    v = np.array(ts)
    return float(np.median(v)), float(np.percentile(v, 95))


res = {}
with torch.no_grad():
    for thr in (1, 4, 10):
        torch.set_num_threads(thr)
        res["eager_%d" % thr] = bench(lambda: m(xb_t))
        res["fused_%d" % thr] = bench(lambda: fused_forward(xb_t))
        print("thr=%-2d  eager %6.2f (p95 %6.2f)   fused %6.2f (p95 %6.2f)"
              % (thr, res["eager_%d" % thr][0], res["eager_%d" % thr][1],
                 res["fused_%d" % thr][0], res["fused_%d" % thr][1]), flush=True)

if threadpool_limits is not None:
    with threadpool_limits(limits=1, user_api="blas"):
        res["numpy_1"] = bench(lambda: np_forward(xb_np))
    print("numpy（BLAS 局部限 1 线程）  %6.2f ms" % res["numpy_1"][0])
else:
    res["numpy_1"] = (float("nan"), float("nan"))
    print("threadpoolctl 不可用，跳过 numpy")

print()
print("fused / eager（1 线程）= %.3f" % (res["fused_1"][0] / res["eager_1"][0]))
print("eager 10 / eager 1      = %.2f" % (res["eager_10"][0] / res["eager_1"][0]))
print("fused 10 / fused 1      = %.2f" % (res["fused_10"][0] / res["fused_1"][0]))

io.open("results/fused_kernel_clean.json", "w", encoding="utf-8").write(json.dumps(
    {"B": B, "T": T, "H": H, "K": K, "steps": STEPS,
     **{k: {"median": round(v[0], 3), "p95": round(v[1], 3)} for k, v in res.items()}},
    indent=1, ensure_ascii=False))
print("\nCLEAN_OK -> results/fused_kernel_clean.json")
