"""n_pairs 细粒度扫描：找 dense acc 落在 0.1~0.9 的中间带配置。

已知：n_pairs=8 和 16 的 dense 都在 0.06~0.07（崩），copy16 饱和在 1.0。
这里扫 n_pairs ∈ {4,6,8,10,12,16} 的 dense（H=1024，600 步，lr=1e-4），
看哪个配置的 dense 真的落在中间带——那才是可比的 2×2 析因基线。
"""
import io
import json
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2
from tasks2 import MQAR

torch.set_flush_denormal(True)
torch.set_num_threads(10)
H, B, STEPS, EVAL_N = 1024, 64, 600, 120
lossf = nn.CrossEntropyLoss()


def run(npairs, seed=0):
    task = MQAR(n_keys=32, n_vals=16, n_pairs=npairs, n_queries=2)
    torch.manual_seed(seed)
    m, _ = models2.build("dense", task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    params = list(m.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)
    rng = np.random.default_rng(1234 + seed)
    for _ in range(5):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        opt.step()
    for _ in range(STEPS):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    m.eval()
    ok = tot = 0
    with torch.no_grad():
        for _ in range(EVAL_N):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    return ok / tot, task.seq_len


rows = []
for npairs in (4, 6, 8, 10, 12, 16):
    acc, seq_len = run(npairs)
    in_band = 0.1 < acc < 0.9
    rows.append({"n_pairs": npairs, "seq_len": seq_len, "acc": round(acc, 4), "in_band": in_band})
    print("n_pairs=%-3d T=%-3d dense acc %.4f  %s"
          % (npairs, seq_len, acc, "IN BAND" if in_band else "out of band"), flush=True)

band = [r for r in rows if r["in_band"]]
print()
print("落在中间带的 n_pairs:", [r["n_pairs"] for r in band] or "none")

io.open("results/npairs_scan.json", "w", encoding="utf-8").write(json.dumps(
    {"H": H, "steps": STEPS, "rows": rows, "in_band": [r["n_pairs"] for r in band]},
    indent=1, ensure_ascii=False))
print("\nNPAIRS_OK -> results/npairs_scan.json")
