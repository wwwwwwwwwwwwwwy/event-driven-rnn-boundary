import time, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(6)
task = tasks2.get("mqar4")
print("验证 models2.EventRNN 的 top-K 是否按 f 精确控制并集\n")
print("%8s %10s %10s %8s %8s" % ("f","每对放电","并集","acc","ms/step"))
for f in (0.05, 0.02, 0.01, 0.005, 0.002):
    torch.manual_seed(0)
    m, _ = models2.build("event@%g" % f, task.n_in, 512)
    head = nn.Linear(512, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters())+list(head.parameters()), lr=1e-3)
    lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(7)
    t0=time.perf_counter()
    for step in range(300):
        xb, yb = task.make_batch(64, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb); feats = torch.stack([o[t] for t in task.out_steps],1)
        lg = head(feats); loss = lossf(lg[:,0], yb[:,0]); loss.backward(); opt.step()
    ms=(time.perf_counter()-t0)/300*1000
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        o=m(xe); acc=float((head(torch.stack([o[t] for t in task.out_steps],1))[:,0].argmax(1)==ye[:,0]).float().mean())
    ex=m.extra()
    print("%8g %9.2f%% %9.1f%% %8.3f %8.2f"
          % (f, 100*ex["pair_rate"], 100*ex["union_frac"], acc, ms))
