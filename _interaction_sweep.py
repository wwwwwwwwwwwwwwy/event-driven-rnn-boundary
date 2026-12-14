"""交互项随覆盖率的变化：interaction(K) = acc(gate+sparse@K) - acc(gate) - acc(sparse@K) + acc(dense)。

若交互项随 K 增大（更稀）而更负，说明「稀疏越强、与门控的冲突越大」——
那是一条可量化的替代关系，比单个 -0.172 更有信息。
H=1024，mqar8，300 步，1 seed。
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
H, B, STEPS, EVAL_N = 1024, 64, 300, 120
task = tasks2.get("mqar8")
lossf = nn.CrossEntropyLoss()
KS = (8, 16, 32, 64)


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
    return ok / tot


dense = run("dense", 1e-4)
gru = run("gru", 3e-3)
print("dense %.4f   gru %.4f" % (dense, gru), flush=True)

rows = []
for K in KS:
    e = run("eventc@%d" % K, 5e-4)
    g = run("sparsegru@%d" % K, 3e-3)
    inter = g - gru - e + dense
    rows.append({"K": K, "density": round(1.0 / K, 4), "dense": round(dense, 4),
                 "gru": round(gru, 4), "eventc": round(e, 4), "sparsegru": round(g, 4),
                 "interaction": round(inter, 4)})
    print("K=%-3d  eventc %.4f  sparsegru %.4f  交互 %+.4f" % (K, e, g, inter), flush=True)

inter = [x["interaction"] for x in rows]
print()
print("交互项 %s  均值 %.4f  极差 %.4f"
      % (" ".join("%+.4f" % x for x in inter), np.mean(inter), max(inter) - min(inter)))
if np.all(np.diff(inter) <= 0):
    print("-> 随 K 增大单调变负：越稀与门控冲突越大")
else:
    print("-> 不单调")

io.open("results/interaction_sweep.json", "w", encoding="utf-8").write(json.dumps(
    {"task": "mqar8", "H": H, "steps": STEPS, "dense": round(dense, 4),
     "gru": round(gru, 4), "rows": rows}, indent=1, ensure_ascii=False))
print("\nINTER_OK -> results/interaction_sweep.json")
