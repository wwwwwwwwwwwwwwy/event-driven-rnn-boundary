"""H=4096 稠密：单进程、1500 步、每 250 步记一次（上一次三路并发被拖死，这次只跑一路）。

目的：判断「稠密在 H=4096 学不起来」是训练预算不足，还是该宽度确实训不动。
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, STEPS, BATCH = 4096, 1500, 64
LR = float(os.environ.get("LR", "3e-4"))
torch.set_num_threads(int(os.environ.get("THREADS", "10")))
task = tasks2.get("mqar4")
OUT = "results/acc_h4096_long_%g.json" % LR

def eval_acc(m, head):
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(128, np.random.default_rng(424242))
        oo = m(xe)
        lg = head(torch.stack([oo[t] for t in task.out_steps], 1))
        return float((lg[:, 0].argmax(1) == ye[:, 0]).float().mean())

torch.manual_seed(1)
m, _ = models2.build("dense", task.n_in, H)
head = nn.Linear(H, task.n_classes)
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=LR)
lossf = nn.CrossEntropyLoss()
rng = np.random.default_rng(1235)

curve = []
t0 = time.perf_counter()
for step in range(1, STEPS + 1):
    xb, yb = task.make_batch(BATCH, rng)
    opt.zero_grad(set_to_none=True)
    o = m(xb)
    lg = head(torch.stack([o[t] for t in task.out_steps], 1))
    lossf(lg[:, 0], yb[:, 0]).backward()
    torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
    opt.step()
    if step % 250 == 0:
        a = eval_acc(m, head)
        m.train()
        curve.append({"step": step, "acc": round(a, 4)})
        io.open(OUT, "w", encoding="utf-8").write(json.dumps(
            {"arch": "dense", "H": H, "lr": LR, "seed": 1, "steps": STEPS,
             "curve": curve, "done": step >= STEPS,
             "ms_per_step": round((time.perf_counter() - t0) / step * 1000, 1)}, indent=1))
        print("lr=%g step=%4d acc=%.3f  %.0fs   %.0f ms/step"
              % (LR, step, a, time.perf_counter() - t0, (time.perf_counter() - t0) / step * 1000),
              flush=True)

print("LONG_OK lr=%g final=%.3f" % (LR, curve[-1]["acc"] if curve else -1))
