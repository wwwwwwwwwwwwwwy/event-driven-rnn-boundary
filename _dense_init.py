"""H=4096 的稠密为什么训不起来？测三件事：
1. 初始化尺度（谱范数由 1.2 决定，理论上 H 越大越接近 2.4）
2. 前向里 h 的饱和度（tanh 输出接近 ±1 的比例）
3. 300 步内的 loss 轨迹

判据：若某个尺度能训起来，则「H=4096 训不起来」是超参问题，不是架构问题。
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

for k in (0.5, 1.0, 2.0):
    torch.manual_seed(0)
    m, _ = models2.build("dense", task.n_in, H)
    with torch.no_grad():
        m.W.mul_(k)
        spec = float(torch.linalg.matrix_norm(m.W, ord=2))
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=3e-4)
    rng = np.random.default_rng(7)
    losses = []
    sat = None
    for step in range(STEPS):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        if step == 0:
            with torch.no_grad():
                sat = float((o[-1].abs() > 0.99).float().mean())
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        loss = lossf(lg[:, 0], yb[:, 0])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        if step % 50 == 0 or step == STEPS - 1:
            losses.append(round(float(loss), 4))
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    rows.append({"scale": k, "spectral_norm": round(spec, 2), "sat_frac": round(sat, 4),
                 "losses": losses, "acc": round(acc, 4)})
    print("scale %.1f  谱范数 %.2f  饱和 %.1f%%  loss %s  acc %.3f"
          % (k, spec, 100 * sat, losses, acc), flush=True)

io.open("results/dense_h4096_init.json", "w", encoding="utf-8").write(
    json.dumps({"H": H, "steps": STEPS, "rows": rows}, indent=1, ensure_ascii=False))
print("INIT_OK")
