"""把训练步拆成 forward / backward / opt，分别算 dense 与 eventc 的比值。

假设：eventc 的稀疏只在 forward 的 h@W 上，backward 要写回全部 W，
所以 backward 的 ratio 应该接近 1.0，训练步的 1.29 是三段的加权平均。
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
B, H, STEPS = 64, 1024, 300
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
ARMS = (("dense", 1e-4), ("eventc@16", 5e-4), ("eventc@64", 5e-4))


def split(arm, lr, seed):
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
    fw = bw = op = 0.0
    for _ in range(STEPS):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        loss = lossf(lg[:, 0], yb[:, 0])
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        t3 = time.perf_counter()
        fw += t1 - t0
        bw += t2 - t1
        op += t3 - t2
    return fw / STEPS * 1000, bw / STEPS * 1000, op / STEPS * 1000


laps = []
for rnd in range(3):
    order = ARMS if rnd % 2 == 0 else tuple(reversed(ARMS))
    lap = {}
    for arm, lr in order:
        lap[arm] = split(arm, lr, rnd % 2)
    laps.append(lap)
    print("轮 %d: %s" % (rnd + 1, "  ".join("%s %.1f" % (a, sum(v)) for a, v in lap.items())), flush=True)

res = {a: tuple(float(np.median([laps[r][a][i] for r in range(3)])) for i in range(3)) for a, _ in ARMS}

print()
for arm in ("eventc@16", "eventc@64"):
    d = res["dense"]
    e = res[arm]
    print("%-12s ratio  fwd %.3f   bwd %.3f   opt %.3f   total %.3f"
          % (arm, d[0] / e[0], d[1] / e[1], d[2] / e[2], sum(d) / sum(e)))

io.open("results/fwd_bwd_split.json", "w", encoding="utf-8").write(json.dumps(
    {"H": H, "B": B, "steps": STEPS, "arms": {k: {"fwd": round(v[0], 2),
                                                 "bwd": round(v[1], 2),
                                                 "opt": round(v[2], 2)} for k, v in res.items()}},
    indent=1, ensure_ascii=False))
print("\nSPLIT_OK -> results/fwd_bwd_split.json")
