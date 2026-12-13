import torch, models2, tasks2, numpy as np
torch.set_num_threads(2)
t=tasks2.get("mqar4")
for a in ("dense","eventx@0.002","eventf@0.002","eventb@0.002","evento@0.002"):
    try:
        torch.manual_seed(0)
        m,_=models2.build(a, t.n_in, 256); m.train()
        x,_=t.make_batch(8,np.random.default_rng(0))
        for _ in range(3): m(x)
        print("%-14s OK 并集 %.3f" % (a, getattr(m,'last_frac',1.0)))
    except Exception as e:
        print("%-14s FAIL %r" % (a, str(e)[:90]))
