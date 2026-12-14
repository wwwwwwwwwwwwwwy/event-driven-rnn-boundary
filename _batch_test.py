"""batch size 轴：事件驱动的盈亏会不会随 batch 翻转。

所有既有实验都固定 batch=64。但在 CPU 上 matmul 的饱和度直接由 batch 决定：
batch=1 时 H×H 的 matmul 是 GEMV（内存受限，并行度低），稀疏省下的算术换不成时间；
batch 大时 matmul 是 GEMM（计算受限），稀疏才有东西可省。
同时固定开销（阈值那套）与 batch 无关，所以它的占比会随 batch 变小。

只测不训练（前向 + 反向 + step 一起），每配置 2 轮 × 20 步。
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
H = 2048
STEPS, ROUNDS = 20, 2
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()

ARMS = (("dense", 1e-4), ("eventt@0.002", 5e-4), ("eventc@16", 5e-4))


def run(m, head, opt, rng, steps, B):
    params = list(m.parameters()) + list(head.parameters())
    w0, c0 = time.perf_counter(), time.process_time()
    for _ in range(steps):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return ((time.perf_counter() - w0) / steps * 1000,
            (time.process_time() - c0) / steps * 1000)


out = {"H": H, "threads": 10, "steps": STEPS, "rows": []}
for B in (1, 8, 32, 64, 256):
    rec = {}
    for arm, lr in ARMS:
        torch.manual_seed(0)
        kw = {"record": True} if arm.startswith("eventt") else {}
        m, _ = models2.build(arm, task.n_in, H, **kw)
        head = nn.Linear(H, task.n_classes)
        opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
        rng = np.random.default_rng(1234)
        for _ in range(5):
            run(m, head, opt, rng, 3, B)
        ws = [run(m, head, opt, rng, STEPS, B) for _ in range(ROUNDS)]
        ex = m.extra() if hasattr(m, "extra") else {}
        rec[arm] = {"wall": round(float(np.median([w for w, _ in ws])), 2),
                    "cpu": round(float(np.median([c for _, c in ws])), 2),
                    "union": ex.get("union_frac")}
    d = rec["dense"]
    row = {"batch": B, "arms": rec,
           "ratio": {k: round(d["wall"] / v["wall"], 3) for k, v in rec.items() if k != "dense"}}
    out["rows"].append(row)
    print("batch=%-4d dense %7.2f ms | " % (B, d["wall"]) +
          "  ".join("%s %7.2f(%.3f)" % (k.split("@")[0], rec[k]["wall"], row["ratio"][k])
                    for k, _ in ARMS if k != "dense"), flush=True)

io.open("results/batch_axis.json", "w", encoding="utf-8").write(
    json.dumps(out, indent=1, ensure_ascii=False))
print("\nBATCH_OK -> results/batch_axis.json")
