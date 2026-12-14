import numpy as np, torch, models2, tasks2
torch.set_num_threads(4)
t = tasks2.get("mqar4")
for arm in ("eventn@0.002", "eventm@0.002"):
    m, _ = models2.build(arm, t.n_in, 256)
    xb, _ = t.make_batch(8, np.random.default_rng(0))
    o = m(xb)
    s = sum(o[k].sum() for k in range(len(o)))
    s.backward()
    print("%-16s ok  union=%.4f  pair=%.5f  z=%.3f" % (arm, m.extra()["union_frac"], m.extra()["pair_rate"], m.extra()["z"]))
