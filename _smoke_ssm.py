import numpy as np, torch, models2, tasks2
torch.set_num_threads(4)
t = tasks2.get("mqar4")
for arm in ("ssm@16", "halfh"):
    m, _ = models2.build(arm, t.n_in, 256)
    xb, _ = t.make_batch(4, np.random.default_rng(0))
    o = m(xb)
    s = sum(o[k].sum() for k in range(len(o)))
    s.backward()
    print("%-10s ok  T=%d  params=%d" % (arm, len(o), sum(p.numel() for p in m.parameters())))
