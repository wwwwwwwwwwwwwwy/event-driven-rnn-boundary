"""校准：把覆盖率换成 2612.00075 的 r —— 被写入关联占 n_pairs 的比例。

写 r 的关联，query 仍从全部 pair 里选，未写入的 pair 只能靠猜。
所以定理预测的召回上界是 r + (1-r)/V（V=16 个值里蒙一个）。
若曲线随 r 线性上升，定理成立；若是阶跃，则与定理矛盾。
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
H, B, STEPS, EVAL_N = 1024, 64, 300, 120
lossf = nn.CrossEntropyLoss()
BASE = dict(n_keys=32, n_vals=16, n_pairs=8, n_queries=2)
RS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


class MQARPartial(MQAR):
    """只写入 r 比例的 key-value 关联；query 覆盖全部 pair。"""

    def __init__(self, r=1.0, **kw):
        super().__init__(**kw)
        self.r = float(r)

    def make_batch(self, n, rng):
        n_w = max(1, int(round(self.r * self.n_pairs)))
        x = torch.zeros(n, self.seq_len, self.n_in)
        y = torch.zeros(n, self.n_out, dtype=torch.long)
        for i in range(n):
            keys = rng.choice(self.K, size=self.n_pairs, replace=False)
            vals = rng.integers(0, self.V, size=self.n_pairs)
            written = set(rng.choice(self.n_pairs, size=n_w, replace=False).tolist())
            t = 0
            for j, (kk, vv) in enumerate(zip(keys, vals)):
                if j in written:
                    x[i, t, kk] = 1.0
                    x[i, t + 1, self.K + vv] = 1.0
                t += 2
            qs = rng.choice(self.n_pairs, size=self.n_queries, replace=False)
            for qi, q in enumerate(qs):
                x[i, t + qi, keys[q]] = 1.0
            x[i, -1, 2 * self.K + self.V] = 1.0
            y[i, 0] = int(vals[qs[0]])
        return x, y


def run(arm, lr, r, seed=0):
    torch.manual_seed(seed)
    task = MQARPartial(r=r, **BASE)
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
        for _ in range(EVAL_N):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    return ms, ok / tot


rows = []
for arm, lr in (("dense", 1e-4), ("eventc@16", 5e-4)):
    for r in RS:
        ms, acc = run(arm, lr, r)
        ub = r + (1 - r) / 16
        rows.append({"arm": arm, "r": r, "ms": round(ms, 2), "acc": round(acc, 4),
                     "upper_bound": round(ub, 4)})
        print("%-12s r=%-4.1f  %7.2f ms  acc %.4f  (上界 %.4f)" % (arm, r, ms, acc, ub), flush=True)

# 线性度：acc 对 r 的斜率
for arm in ("dense", "eventc@16"):
    vs = [x for x in rows if x["arm"] == arm]
    slope, icept = np.polyfit([x["r"] for x in vs], [x["acc"] for x in vs], 1)
    ss = np.sum((np.array([x["acc"] for x in vs]) - (icept + slope * np.array([x["r"] for x in vs]))) ** 2)
    ss_t = np.sum((np.array([x["acc"] for x in vs]) - np.mean([x["acc"] for x in vs])) ** 2)
    print("%-12s acc ≈ %.3f + %.3f·r   R2 %.3f" % (arm, icept, slope, 1 - ss / ss_t))

io.open("results/r_sweep.json", "w", encoding="utf-8").write(json.dumps(
    {"H": H, "B": B, "steps": STEPS, "eval_n": EVAL_N, "rs": list(RS), "rows": rows},
    indent=1, ensure_ascii=False))
print("\nRSWEEP_OK -> results/r_sweep.json")
