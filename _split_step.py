"""把「一步训练」拆成 forward / backward / step 三段，定位 115 -> 406 ms 的来源。

同时每 50 步统计 Adam exp_avg 里 denormal 的比例——
denormal 若真在 exp_avg，step 段会先变慢，forward 不受影响。
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2

torch.set_num_threads(10)
FTZ = torch.set_flush_denormal(True)
print("flush_denormal ->", FTZ, flush=True)

H = int(os.environ.get("H", "2048"))
STEPS = int(os.environ.get("STEPS", "800"))
B = 64
ARM = os.environ.get("ARM", "dense")
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()

torch.manual_seed(0)
m, _ = models2.build(ARM, task.n_in, H)
head = nn.Linear(H, task.n_classes)
params = list(m.parameters()) + list(head.parameters())
opt = torch.optim.Adam(params, lr=1e-4 if ARM == "dense" else 5e-4)
rng = np.random.default_rng(1234)

DN = 1.18e-38


def denorm_frac():
    tot = dn = 0
    for st in opt.state.values():
        ea = st.get("exp_avg")
        if ea is not None:
            tot += ea.numel()
            dn += int((ea.abs() < DN).sum())
    return dn, tot


rows = []
for step in range(1, STEPS + 1):
    xb, yb = task.make_batch(B, rng)
    opt.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    o = m(xb)
    lg = head(torch.stack([o[t] for t in task.out_steps], 1))
    t1 = time.perf_counter()
    loss = lossf(lg[:, 0], yb[:, 0])
    loss.backward()
    t2 = time.perf_counter()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    t3 = time.perf_counter()
    rows.append(((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000, float(loss)))
    if step % 50 == 0 or step == 1:
        a = np.array([[r[0], r[1], r[2]] for r in rows[-50:]])
        dn, tot = denorm_frac()
        print("step %4d  fwd %6.2f  bwd %6.2f  step %6.2f  total %6.2f ms   denorm %5.2f%% (%d/%d)  loss %.4f"
              % (step, a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), a.sum(axis=1).mean(),
                 100.0 * dn / max(tot, 1), dn, tot, rows[-1][3]), flush=True)

v = np.array([[r[0], r[1], r[2]] for r in rows])
print()
print("全段  fwd %6.2f  bwd %6.2f  step %6.2f  total %6.2f ms"
      % (v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean(), v.sum(axis=1).mean()))
for lo, hi, tag in ((0, len(v) // 4, "前 1/4"), (len(v) // 4, len(v) // 2, "1/4-1/2"),
                    (len(v) // 2, 3 * len(v) // 4, "1/2-3/4"), (3 * len(v) // 4, len(v), "后 1/4")):
    s = v[lo:hi]
    print("  %-9s fwd %6.2f  bwd %6.2f  step %6.2f  total %6.2f" % (tag, s[:, 0].mean(), s[:, 1].mean(), s[:, 2].mean(), s.sum(axis=1).mean()))
