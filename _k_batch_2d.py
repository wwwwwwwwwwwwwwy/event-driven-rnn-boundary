"""K × batch 二维交叉：判断「越稀越快」与「batch 越大越快」是可加还是相乘。

H=1024，mqar4。dense 与 K 无关，每个 batch 只测一次。
若相乘：ratio(K=64,b) / ratio(K=16,b) 在所有 b 上相同。
若可加：ratio(K=64,b) - ratio(K=16,b) 在所有 b 上相同。
"""
import io
import json
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2

torch.set_flush_denormal(True)
torch.set_num_threads(10)
H, STEPS = 1024, 300
BATCHES = (16, 64, 256)
KS = (16, 64)
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()


def run(arm, lr, B, seed=0):
    torch.manual_seed(seed)
    m, _ = models2.build(arm, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    params = list(m.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(1234 + seed)
    for _ in range(5):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        opt.step()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    ms = (time.perf_counter() - t0) / STEPS * 1000
    m.eval()
    ok = tot = 0
    with torch.no_grad():
        for _ in range(60):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    return ms, ok / tot


rows = []
for B in BATCHES:
    dms, dacc = run("dense", 1e-4, B)
    print("batch=%-4d dense      %8.2f ms  acc %.4f" % (B, dms, dacc), flush=True)
    for K in KS:
        ems, eacc = run("eventc@%d" % K, 5e-4, B)
        rows.append({"batch": B, "K": K, "dense_ms": round(dms, 2), "event_ms": round(ems, 2),
                     "ratio": round(dms / ems, 3), "dense_acc": round(dacc, 4),
                     "event_acc": round(eacc, 4)})
        print("batch=%-4d eventc@%-3d %8.2f ms  ratio %.3f  acc %.4f"
              % (B, K, ems, dms / ems, eacc), flush=True)

# 可加 vs 相乘
print()
tab = {(r["batch"], r["K"]): r["ratio"] for r in rows}
print("%-8s %10s %10s %10s %10s" % ("batch", "K=16", "K=64", "K 的倍率", "K 的差值"))
for B in BATCHES:
    r16, r64 = tab[(B, 16)], tab[(B, 64)]
    print("%-8d %10.3f %10.3f %10.3f %10.3f" % (B, r16, r64, r64 / r16, r64 - r16))
mults = [tab[(B, 64)] / tab[(B, 16)] for B in BATCHES]
diffs = [tab[(B, 64)] - tab[(B, 16)] for B in BATCHES]
print()
print("K 的倍率: %s  CV %.1f%%" % (" ".join("%.3f" % x for x in mults), 100 * np.std(mults, ddof=1) / np.mean(mults)))
print("K 的差值: %s  CV %.1f%%" % (" ".join("%.3f" % x for x in diffs), 100 * np.std(diffs, ddof=1) / np.mean(diffs)))
print("-> 倍率 CV 更小说明更接近「相乘」，差值 CV 更小说明更接近「可加」")

io.open("results/k_batch_2d.json", "w", encoding="utf-8").write(json.dumps(
    {"H": H, "task": "mqar4", "steps": STEPS, "rows": rows,
     "multipliers": [round(x, 3) for x in mults], "diffs": [round(x, 3) for x in diffs]},
    indent=1, ensure_ascii=False))
print("\nKBATCH_OK -> results/k_batch_2d.json")
