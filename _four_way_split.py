"""把训练步拆成 fwd / bwd / clip / opt 四段，定位 opt 那 0.83 落在哪里。

clip_grad_norm_ 要遍历全部梯度算范数；opt.step() 也要遍历全部参数。
如果 clip 是瓶颈，那 §4aj/§4ak 的两次解释都要改。
交替三轮取中位，避免时段偏差。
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
ARMS = (("dense", 1e-4), ("eventc@16", 5e-4))


def one(arm, lr, seed):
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
    a = np.zeros(4)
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
        t3 = time.perf_counter()
        opt.step()
        t4 = time.perf_counter()
        a += np.array([t1 - t0, t2 - t1, t3 - t2, t4 - t3])
    return a / STEPS * 1000


laps = []
for rnd in range(3):
    order = ARMS if rnd % 2 == 0 else tuple(reversed(ARMS))
    lap = {arm: one(arm, lr, rnd % 2) for arm, lr in order}
    laps.append(lap)
    print("轮 %d: %s" % (rnd + 1, "  ".join(
        "%s fwd %.1f bwd %.1f clip %.1f opt %.1f" % (k, v[0], v[1], v[2], v[3])
        for k, v in lap.items())), flush=True)

res = {arm: [float(np.median([laps[r][arm][i] for r in range(3)])) for i in range(4)] for arm, _ in ARMS}
print()
print("%-12s %7s %7s %7s %7s %7s" % ("arm", "fwd", "bwd", "clip", "opt", "total"))
for arm, v in res.items():
    print("%-12s %7.2f %7.2f %7.2f %7.2f %7.2f" % (arm, v[0], v[1], v[2], v[3], sum(v)))
d = res["dense"]
e = res["eventc@16"]
print()
print("%-12s %7s %7s %7s %7s %7s" % ("ratio", "fwd", "bwd", "clip", "opt", "total"))
print("%-12s %7.3f %7.3f %7.3f %7.3f %7.3f"
      % ("dense/event", d[0] / e[0], d[1] / e[1], d[2] / e[2], d[3] / e[3], sum(d) / sum(e)))

io.open("results/four_way_split.json", "w", encoding="utf-8").write(json.dumps(
    {"H": H, "B": B, "steps": STEPS,
     "arms": {k: {"fwd": round(v[0], 3), "bwd": round(v[1], 3),
                  "clip": round(v[2], 3), "opt": round(v[3], 3),
                  "total": round(sum(v), 3)} for k, v in res.items()}},
    indent=1, ensure_ascii=False))
print("\nFOURWAY_OK -> results/four_way_split.json")
