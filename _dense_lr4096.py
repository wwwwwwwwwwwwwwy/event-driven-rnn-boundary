"""H=4096 的稠密：loss 在 300 步里反而上升（2.83→2.94），不是学得慢而是发散。
测更大的 lr 与梯度裁剪阈值，看能不能把它拉回学习区。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
torch.set_flush_denormal(True)
H = int(os.environ.get("H", "4096"))
STEPS = int(os.environ.get("STEPS", "300"))
BATCH = 64
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
rows = []

CFG = [(3e-4, 1.0), (1e-3, 1.0), (3e-3, 1.0), (1e-2, 1.0), (3e-3, 0.1)]

for lr, clip in CFG:
    torch.manual_seed(0)
    m, _ = models2.build("dense", task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    rng = np.random.default_rng(7)
    losses = []
    gnorms = []
    for step in range(STEPS):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        loss = lossf(lg[:, 0], yb[:, 0])
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(
            list(m.parameters()) + list(head.parameters()), clip))
        opt.step()
        if step % 60 == 0 or step == STEPS - 1:
            losses.append(round(float(loss.detach()), 4))
            gnorms.append(round(gn, 3))
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    rows.append({"lr": lr, "clip": clip, "losses": losses, "gnorms": gnorms, "acc": round(acc, 4)})
    print("lr=%-8g clip=%-4g  loss %s  |g| %s  acc %.3f"
          % (lr, clip, losses, gnorms, acc), flush=True)

io.open("results/dense_h4096_lr.json", "w", encoding="utf-8").write(
    json.dumps({"H": H, "steps": STEPS, "rows": rows}, indent=1, ensure_ascii=False))
print("LR4096_OK")
