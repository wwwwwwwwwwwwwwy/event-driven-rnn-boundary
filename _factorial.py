"""mqar8 的归因析因：激活 × 覆盖率 与 门控 × 覆盖率。

完整 2×2×2 需要 8 格；这里做两个 2×2 面（共用 dense 与 eventc 两格）：
面 A（无门控）：tanh/relu × 全/稀疏   -> Dense, ReluElman, eventc, ReluEventc
面 B（tanh）：    无门控/有门控 × 全/稀疏 -> Dense, GRU, eventc, SparseGRU
检验：效应是可加还是有交互（2×2 交互项 = 对角之和的差）。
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
H, B, STEPS, EVAL_N = 1024, 64, 600, 120
import os
task = tasks2.get(os.environ.get("TASK", "mqar8"))
lossf = nn.CrossEntropyLoss()
ARMS = (("dense", 1e-4), ("relu", 1e-3), ("eventc@16", 5e-4),
        ("relueventc@16", 5e-4), ("gru", 3e-3), ("sparsegru@16", 3e-3))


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

A = {"tanh": res["dense"]["acc"], "relu": res["relu"]["acc"],
     "tanh+sparse": res["eventc@16"]["acc"], "relu+sparse": res["relueventc@16"]["acc"]}
Bf = {"noGate": res["dense"]["acc"], "gate": res["gru"]["acc"],
      "noGate+sparse": res["eventc@16"]["acc"], "gate+sparse": res["sparsegru@16"]["acc"]}

ia = A["relu+sparse"] - A["relu"] - A["tanh+sparse"] + A["tanh"]
ib = Bf["gate+sparse"] - Bf["gate"] - Bf["noGate+sparse"] + Bf["noGate"]
print()
print("面 A（激活×覆盖率） 交互项 = %.4f  (relu+sparse %.4f - relu %.4f - tanh+sparse %.4f + tanh %.4f)"
      % (ia, A["relu+sparse"], A["relu"], A["tanh+sparse"], A["tanh"]))
print("面 B（门控×覆盖率） 交互项 = %.4f  (gate+sparse %.4f - gate %.4f - noGate+sparse %.4f + noGate %.4f)"
      % (ib, Bf["gate+sparse"], Bf["gate"], Bf["noGate+sparse"], Bf["noGate"]))
print()
print("判读：|交互项| < 0.01 -> 可加；否则有交互")

io.open("results/factorial_%s.json" % os.environ.get("TASK", "mqar8"), "w", encoding="utf-8").write(json.dumps(
    {"task": os.environ.get("TASK", "mqar8"), "H": H, "steps": STEPS, "arms": res,
     "interaction_activation_x_coverage": round(ia, 4),
     "interaction_gating_x_coverage": round(ib, 4)},
    indent=1, ensure_ascii=False))
print("\nFACTORIAL_OK -> results/factorial.json")
