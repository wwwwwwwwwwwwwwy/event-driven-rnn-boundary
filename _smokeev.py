import torch, numpy as np, models2, tasks2
torch.set_num_threads(2)
t = tasks2.get("mqar4")
for name, mk in (("eventb", lambda: models2.EventBalRNN(t.n_in, 64, f_target=0.02, learnable_bias=False)),
                 ("evento", lambda: models2.EventOptRNN(t.n_in, 64, f_target=0.02))):
    torch.manual_seed(0)
    m = mk(); m.train()
    x, _ = t.make_batch(8, np.random.default_rng(0))
    for _ in range(6):
        m(x)
    ex = m.extra()
    print("%-7s 并集 %.3f | ever %s" % (name, m.last_frac, ex.get("distinct_frac", "N/A")))
