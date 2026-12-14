import numpy as np
import torch
import models2, tasks2

torch.set_num_threads(4)
torch.set_flush_denormal(True)
t = tasks2.get("mqar4")

for arm in ("eventt@0.002", "eventl@0.002#1", "eventl@0.002#2", "eventl@0.002#4", "eventl@0.002#8", "eventl@0.002#16"):
    m, _ = models2.build(arm, t.n_in, 256, record=True)
    xb, yb = t.make_batch(8, np.random.default_rng(0))
    o = m(xb)
    s = sum(o[k].sum() for k in range(len(o)))
    s.backward()
    print("%-18s ok  T=%d  union=%.4f  pair=%.5f  z=%.3f  params=%d"
          % (arm, len(o), m.extra()["union_frac"], m.extra()["pair_rate"], m.extra()["z"],
             sum(p.numel() for p in m.parameters())))
