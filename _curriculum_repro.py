"""复现 arXiv 2609.16183 的 distance curriculum，看能否把 dense 从 0.065 推上去。

mqar 的距离定义：pair i 的 key 在位置 2i，query 在 2*n_pairs 及之后，
所以 query 到 pair i 的距离 = 2*n_pairs + qi - 2i。
i 越大越近（最后配对的 key 离 query 最近）。

curriculum：把「允许 query 的 pair 索引」从最靠近的若干个逐步放开到全部。
"""
import io
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2
from tasks2 import MQAR

torch.set_flush_denormal(True)
torch.set_num_threads(10)
H, B = 1024, 64
STEPS = 600
EVAL_N = 120
lossf = nn.CrossEntropyLoss()


class MQARCurric(MQAR):
    """可限制最大召回距离的 MQAR。max_dist=None 表示不限制（等价原版）。"""

    def __init__(self, max_dist=None, **kw):
        super().__init__(**kw)
        self.max_dist = max_dist

    def make_batch(self, n, rng):
        x = torch.zeros(n, self.seq_len, self.n_in)
        y = torch.zeros(n, self.n_out, dtype=torch.long)
        base = 2 * self.n_pairs
        # pair i 到第一个 query 的距离；i 越大越近
        dists = [base - 2 * i for i in range(self.n_pairs)]
        keep = list(range(self.n_pairs))
        if self.max_dist is not None:
            keep = [i for i in range(self.n_pairs) if dists[i] <= self.max_dist]
            if len(keep) < self.n_queries:
                keep = list(range(self.n_pairs - self.n_queries, self.n_pairs))
        for i in range(n):
            keys = rng.choice(self.K, size=self.n_pairs, replace=False)
            vals = rng.integers(0, self.V, size=self.n_pairs)
            t = 0
            for kk, vv in zip(keys, vals):
                x[i, t, kk] = 1.0
                x[i, t + 1, self.K + vv] = 1.0
                t += 2
            qs = rng.choice(keep, size=self.n_queries, replace=False)
            for qi, q in enumerate(qs):
                x[i, t + qi, keys[q]] = 1.0
            x[i, -1, 2 * self.K + self.V] = 1.0
            y[i, 0] = int(vals[qs[0]])
        return x, y


BASE = dict(n_keys=32, n_vals=16, n_pairs=8, n_queries=2)
MAXD = 2 * BASE["n_pairs"] + BASE["n_queries"] - 1  # 全部距离的上界


def sched(step):
    """三段式：前 1/3 只给最近的 3 对，中间 5 对，最后全部。"""
    if step < STEPS // 3:
        return 2 * 3 + 2          # 只允许最后 3 对
    if step < 2 * STEPS // 3:
        return 2 * 5 + 2          # 最后 5 对
    return None                   # 全部


def run(arm, lr, seed, curric):
    torch.manual_seed(seed)
    task = MQARCurric(max_dist=(sched(0) if curric else None), **BASE)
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
    for step in range(STEPS):
        if curric:
            task.max_dist = sched(step)
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    ms = (time.perf_counter() - t0) / STEPS * 1000
    task.max_dist = None          # 评测一律用全距离
    m.eval()
    ok = tot = 0
    with torch.no_grad():
        for _ in range(EVAL_N):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    return ms, ok / tot


rows = []
for arm, lr, cur in (("dense", 1e-4, False), ("dense", 1e-4, True),
                     ("dense", 5e-4, True), ("eventc@16", 5e-4, True)):
    ms, acc = run(arm, lr, 0, cur)
    tag = arm + ("+curric" if cur else "")
    if arm == "dense" and lr != 1e-4:
        tag += "@%g" % lr
    rows.append({"arm": tag, "ms": round(ms, 2), "acc": round(acc, 4)})
    print("%-22s %8.2f ms  acc %.4f" % (tag, ms, acc), flush=True)

io.open("results/curriculum_repro.json", "w", encoding="utf-8").write(
    json.dumps({"H": H, "B": B, "steps": STEPS, "eval_n": EVAL_N, "max_dist": MAXD,
                "rows": rows}, indent=1, ensure_ascii=False))
print("\nREPRO_OK -> results/curriculum_repro.json")
