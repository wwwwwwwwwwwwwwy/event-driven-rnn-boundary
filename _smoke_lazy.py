import numpy as np, torch, torch.nn as nn
import models_lazy, models2, tasks2
torch.set_num_threads(6)
torch.set_flush_denormal(True)
t = tasks2.get("mqar4")
for R in (1, 4):
    torch.manual_seed(0)
    m = models_lazy.EventLazyRNN(t.n_in, 512, R=R)
    head = nn.Linear(512, t.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
    lf = nn.CrossEntropyLoss()
    rng = np.random.default_rng(0)
    for i in range(6):
        xb, yb = t.make_batch(16, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[k] for k in t.out_steps], 1))
        l = lf(lg[:, 0], yb[:, 0])
        l.backward()
        opt.step()
    print("R=%d  ok  loss %.4f  idx %d" % (R, float(l), m.extra()["union_frac"]*512))
