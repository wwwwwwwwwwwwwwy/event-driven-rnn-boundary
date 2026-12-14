"""直接测 eventc 一步里的 T_mm（h_lo@W_lo）与 T_fix（其余所有），检验 Amdahl 分解。

预期：
  T_mm  ∝ H²   （64 × H/16 @ H/16 × H = 4H² MAC/步）
  T_fix ∝ H    （W_in: 64×n_in@n_in×H、tanh: 64H、cat: H）

若两条都成立，ratio 的 Amdahl 形式就站得住；否则 0.31 只能降级为经验拟合。
"""
import io
import json
import time
import numpy as np
import torch
import models2, tasks2

torch.set_flush_denormal(True)
torch.set_num_threads(10)
B, T, K = 64, 11, 16
REPS = 60
task = tasks2.get("mqar4")
rng = np.random.default_rng(1234)
xb_np, _ = task.make_batch(B, rng)
xb = torch.from_numpy(np.asarray(xb_np, dtype=np.float32))

rows = []
for H in (256, 512, 1024, 2048, 4096):
    torch.manual_seed(0)
    m, _ = models2.build("eventc@%d" % K, task.n_in, H)
    m.eval()
    blk = H // K
    W = m.W.detach()
    W_in = m.W_in
    lam = float(m.lam)
    hi = [min(H, (b + 1) * blk) for b in range(K)]

    acc_mm = acc_fix = 0.0
    with torch.no_grad():
        for _ in range(5):
            u = torch.zeros(B, H)
            h = torch.zeros(B, H)
            for t in range(T):
                b = t % K
                lo = b * blk
                u = lam * u + W_in(xb[:, t])
                u = u + h[:, lo:hi[b]] @ W[:, lo:hi[b]].t()
                new = torch.tanh(u)
                h = torch.cat([h[:, :lo], new[:, lo:hi[b]], h[:, hi[b]:]], dim=1)
        for _ in range(REPS):
            u = torch.zeros(B, H)
            h = torch.zeros(B, H)
            for t in range(T):
                b = t % K
                lo = b * blk
                t0 = time.perf_counter()
                u = lam * u + W_in(xb[:, t])
                t1 = time.perf_counter()
                u = u + h[:, lo:hi[b]] @ W[:, lo:hi[b]].t()
                t2 = time.perf_counter()
                new = torch.tanh(u)
                t3 = time.perf_counter()
                h = torch.cat([h[:, :lo], new[:, lo:hi[b]], h[:, hi[b]:]], dim=1)
                t4 = time.perf_counter()
                acc_fix += (t1 - t0) + (t3 - t2) + (t4 - t3)
                acc_mm += (t2 - t1)
    mm_ms = acc_mm / REPS * 1000
    fix_ms = acc_fix / REPS * 1000
    rows.append({"H": H, "T_mm_ms": round(mm_ms, 3), "T_fix_ms": round(fix_ms, 3),
                 "T_total_ms": round(mm_ms + fix_ms, 3),
                 "mm_share": round(mm_ms / (mm_ms + fix_ms), 4)})
    print("H=%-5d  T_mm %7.2f ms  T_fix %7.2f ms  total %7.2f  mm 占比 %.1f%%"
          % (H, mm_ms, fix_ms, mm_ms + fix_ms, 100 * mm_ms / (mm_ms + fix_ms)), flush=True)

Hs = np.array([r["H"] for r in rows], dtype=float)
for key in ("T_mm_ms", "T_fix_ms"):
    y = np.log(np.array([r[key] for r in rows], dtype=float))
    b, a = np.polyfit(np.log(Hs), y, 1)
    r2 = 1.0 - np.sum((y - (a + b * np.log(Hs))) ** 2) / np.sum((y - y.mean()) ** 2)
    print("%s ∝ H^%.3f   (log R2 = %.3f)" % (key, b, r2))

io.open("results/amdahl_split.json", "w", encoding="utf-8").write(
    json.dumps({"B": B, "T": T, "K": K, "reps": REPS, "rows": rows}, indent=1, ensure_ascii=False))
print("\nAMDAHL_OK -> results/amdahl_split.json")
