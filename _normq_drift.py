"""诊断：eventn 的放电率/并集在训练中会不会漂移（这是 H=1024 逐块比值下滑的嫌疑）。"""
import io, json
import numpy as np, torch, torch.nn as nn
import models2, tasks2

torch.set_num_threads(4)
task = tasks2.get("mqar4")
H, BATCH = 1024, 64

for arch in ("eventn@0.002", "eventb@0.002"):
    torch.manual_seed(1)
    m, _ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
    lossf = nn.CrossEntropyLoss()
    rng = np.random.default_rng(1235)
    print("=== %s ===" % arch)
    print("%6s %10s %10s %8s" % ("step", "实测率", "并集", "z" if "eventn" in arch else "thr"))
    for step in range(1, 961):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        if step % 160 == 0:
            ex = m.extra()
            zt = ex.get("z", float(getattr(m, "thr", 0)))
            print("%6d %9.3f%% %9.2f%% %8.3f"
                  % (step, 100 * ex["pair_rate"], 100 * ex["union_frac"], zt), flush=True)
print("DRIFT_OK")
