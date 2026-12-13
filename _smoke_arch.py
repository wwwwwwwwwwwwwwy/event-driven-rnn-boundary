import numpy as np, torch, time
import torch.nn as nn
import models2, tasks2
torch.set_num_threads(6)
task = tasks2.get("mqar4")
print("task mqar4 n_in=%d C=%d T=%d out_steps=%s" % (task.n_in, task.n_classes, task.seq_len, task.out_steps))
names = ["dense","gru","lstm","blockdiag","diagssm","attn","hopfield","delta","event@0.05","event@0.01","event@0.002"]
for H in (128, 256, 512):
    print("\n--- H=%d ---" % H)
    for name in names:
        try:
            torch.manual_seed(0)
            m, fam = models2.build(name, task.n_in, H)
            head = nn.Linear(H, task.n_classes)
            P = sum(p.numel() for p in m.parameters()) + sum(p.numel() for p in head.parameters())
            x, y = task.make_batch(8, np.random.default_rng(0))
            m.train()
            t0=time.perf_counter()
            outs = m(x)
            feats = torch.stack([outs[t] for t in task.out_steps], dim=1)
            logits = head(feats)
            loss = sum(nn.functional.cross_entropy(logits[:,i], y[:,i]) for i in range(logits.shape[1]))/logits.shape[1]
            loss.backward()
            dt=(time.perf_counter()-t0)*1000
            ex = m.extra() if hasattr(m,"extra") else {}
            print("  %-12s params %7d  fam %-5s  fwd+bwd %7.1f ms  %s" % (name, P, fam, dt, ex))
        except Exception as e:
            print("  %-12s FAIL %r" % (name, e))
