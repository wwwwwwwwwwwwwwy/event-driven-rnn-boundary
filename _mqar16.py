"""更难的 MQAR（n_pairs=16, T=35）：给替代关系找第二个非饱和测量点。

mqar8 的 n_pairs=8；这里翻倍到 16，T 从 19 涨到 35。
四臂 dense / gru / eventc@16 / sparsegru@16，H=1024，600 步。
目标：四臂都落在 0.1~0.9 的中间区间，才有资格算交互项。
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
task = MQAR(n_keys=32, n_vals=16, n_pairs=16, n_queries=2)
lossf = nn.CrossEntropyLoss()
ARMS = (("dense", 1e-4), ("gru", 3e-3), ("eventc@16", 5e-4), ("sparsegru@16", 3e-3))

print("task: n_pairs=%d n_queries=%d seq_len=%d n_in=%d n_classes=%d"
      % (task.n_pairs, task.n_queries, task.seq_len, task.n_in, task.n_classes), flush=True)


def run(arm, lr, seed=0):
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
        for _ in range(EVAL_N):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    return ms, ok / tot, sum(p.numel() for p in m.parameters())


res = {}
for arm, lr in ARMS:
    ms, acc, npar = run(arm, lr)
    res[arm] = {"ms": round(ms, 2), "acc": round(acc, 4), "params": npar}
    print("%-16s %8.2f ms  acc %.4f  params %d" % (arm, ms, acc, npar), flush=True)

inter = res["sparsegru@16"]["acc"] - res["gru"]["acc"] - res["eventc@16"]["acc"] + res["dense"]["acc"]
accs = [res[a]["acc"] for a, _ in ARMS]
lo, hi = 1.0 / 16, 0.9
print()
print("acc 区间 [%.4f, %.4f]" % (min(accs), max(accs)))
print("是否全体落在 (%.4f, %.2f) 的未饱和带: %s"
      % (lo, hi, all(lo < x < hi for x in accs)))
print("交互项（门控×覆盖率）= %+.4f" % inter)
print("mqar8 上是 -0.1633 ~ -0.1818")

io.open("results/mqar16_factorial.json", "w", encoding="utf-8").write(json.dumps(
    {"task": "mqar_npairs16", "n_pairs": 16, "seq_len": task.seq_len, "H": H, "steps": STEPS,
     "arms": res, "interaction": round(inter, 4),
     "all_unsaturated": bool(all(lo < x < hi for x in accs))},
    indent=1, ensure_ascii=False))
print("\nMQAR16_OK -> results/mqar16_factorial.json")
