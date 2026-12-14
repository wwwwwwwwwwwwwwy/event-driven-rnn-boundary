"""多层块轮转的相位：两层的活跃块同步 vs 错开。

Clockwork RNN 只有单层，多层时「两层是否同时卡在同一块」是一个新自由度。
用 2 层 dense 作基准，eventc2@K#gap 里 gap=0 同步、gap=K/2 错开一半。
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
torch.set_num_threads(10)
B = 64
H = int(os.environ.get("H", "256"))
TOTAL = int(os.environ.get("TOTAL", "600"))
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "0,1,2").split(","))
EVAL_N = int(os.environ.get("EVAL_N", "100"))
K = int(os.environ.get("K", "16"))
task = tasks2.get(os.environ.get("TASK", "copy8"))
lossf = nn.CrossEntropyLoss()


class Dense2(nn.Module):
    def __init__(self, n_in, H):
        super().__init__()
        self.l0 = models2.DenseRNN(n_in, H)
        self.l1 = models2.DenseRNN(H, H)

    def forward(self, x):
        h0 = self.l0(x)
        return self.l1(torch.stack(h0, 1))

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


def eval_acc(m, head, rng, n=EVAL_N):
    m.eval()
    ok = tot = 0
    with torch.no_grad():
        for _ in range(n):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    m.train()
    return ok / tot


def make(arm):
    torch.manual_seed(0)
    if arm == "dense2":
        return Dense2(task.n_in, H)
    return models2.build(arm, task.n_in, H)[0]


ARMS = ("dense2", "eventc2@%d#0" % K, "eventc2@%d#%d" % (K, K // 2))
rows = []
for arm in ARMS:
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = make(arm)
        head = nn.Linear(H, task.n_classes)
        params = list(m.parameters()) + list(head.parameters())
        opt = torch.optim.Adam(params, lr=5e-4 if arm != "dense2" else 1e-4)
        rng = np.random.default_rng(1234 + seed)
        t0 = time.perf_counter()
        for step in range(1, TOTAL + 1):
            xb, yb = task.make_batch(B, rng)
            opt.zero_grad(set_to_none=True)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            lossf(lg[:, 0], yb[:, 0]).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        secs = time.perf_counter() - t0
        acc = eval_acc(m, head, rng)
        rows.append({"arm": arm, "seed": seed, "acc": round(acc, 4), "secs": round(secs, 1)})
        print("%-18s seed=%d  acc %.4f  %.1fs" % (arm, seed, acc, secs), flush=True)
    _a = [r["acc"] for r in rows if r["arm"] == arm]
    _s = [r["secs"] for r in rows if r["arm"] == arm]
    print("  -> %-18s acc %.4f +- %.4f  %.1fs" % (arm, np.mean(_a), np.std(_a, ddof=1), np.mean(_s)), flush=True)

io.open("results/phase2layer_%s_h%d.json" % (os.environ.get("TASK", "copy8"), H), "w",
        encoding="utf-8").write(json.dumps(
            {"H": H, "task": os.environ.get("TASK", "copy8"), "K": K, "total": TOTAL,
             "seeds": list(SEEDS), "rows": rows}, indent=1, ensure_ascii=False))
print("\nPHASE_OK")
