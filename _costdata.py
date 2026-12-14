"""为成本模型采集绝对值：12 个训练配置 + 4 个留出配置。

模型假设（两个都是线性，可以用最小二乘）：
  T_dense = k_elem * H^2 + k_mm * B * H^2
  T_event = c_fixed(thr) + k_elem * H^2 + k_mm * density * B * H^2

其中 c_fixed(thr) 是每步的固定开销（算子数 × fork-join），按线程数分档。
"""
import io
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2

torch.set_flush_denormal(True)
STEPS = int(os.environ.get("STEPS", "15"))
ROUNDS = int(os.environ.get("ROUNDS", "3"))
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()

CFG = [
    # (H, threads, batch, K, split)
    (512, 1, 16, 8, "train"), (512, 10, 64, 16, "train"), (512, 4, 256, 8, "train"),
    (1024, 1, 64, 16, "train"), (1024, 10, 16, 8, "train"), (1024, 4, 256, 16, "train"),
    (1024, 10, 256, 8, "train"), (2048, 1, 16, 16, "train"), (2048, 10, 64, 8, "train"),
    (2048, 4, 64, 16, "train"), (2048, 10, 256, 8, "train"), (512, 10, 16, 8, "train"),
    (1024, 4, 64, 8, "heldout"), (2048, 1, 256, 16, "heldout"),
    (512, 4, 64, 16, "heldout"), (1024, 10, 64, 16, "heldout"),
]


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


def measure(arm, H, thr, B, K):
    torch.set_num_threads(thr)
    torch.manual_seed(0)
    spec = "dense" if arm == "dense" else "eventc@%d" % K
    m, _ = models2.build(spec, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()),
                           lr=1e-4 if arm == "dense" else 5e-4)
    rng = np.random.default_rng(1234)
    for _ in range(5):
        run(m, head, opt, rng, 3, B)
    ws, cs = [], []
    for _ in range(ROUNDS):
        w, c = run(m, head, opt, rng, STEPS, B)
        ws.append(w)
        cs.append(c)
    return float(np.median(ws)), float(np.median(cs))


rows = []
for H, thr, B, K, split in CFG:
    dw, dc = measure("dense", H, thr, B, K)
    ew, ec = measure("event", H, thr, B, K)
    row = {"H": H, "threads": thr, "batch": B, "K": K, "density": 1.0 / K, "split": split,
           "dense_wall": round(dw, 2), "event_wall": round(ew, 2),
           "dense_cpu": round(dc, 2), "event_cpu": round(ec, 2),
           "ratio_wall": round(dw / ew, 3), "ratio_cpu": round(dc / ec, 3)}
    rows.append(row)
    print("%-7s H=%-5d thr=%-2d B=%-4d K=%-3d  dense %8.2f  event %8.2f  ratio %.3f"
          % (split, H, thr, B, K, dw, ew, dw / ew), flush=True)

io.open("results/cost_model_data.json", "w", encoding="utf-8").write(
    json.dumps({"task": "mqar4", "steps": STEPS, "rounds": ROUNDS, "rows": rows},
               indent=1, ensure_ascii=False))
print("\nCOSTDATA_OK -> results/cost_model_data.json")
