"""dense 在 H=4096 再试一个 lr（1e-3），判断「学不起来」是不是 lr 问题。"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, STEPS, BATCH = 4096, 960, 64
task = tasks2.get("mqar4")
LR = float(os.environ.get("LR", "1e-3"))
PATH = "results/acc_h4096_probe.json"

torch.set_num_threads(int(os.environ.get("THREADS", "6")))
out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
if any(abs(r["lr"] - LR) < 1e-12 for r in out):
    print("已有 lr=%g，跳过" % LR); raise SystemExit

torch.manual_seed(1)
m, _ = models2.build("dense", task.n_in, H)
head = nn.Linear(H, task.n_classes)
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=LR)
lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(1235)
for _ in range(STEPS):
    xb, yb = task.make_batch(BATCH, rng)
    opt.zero_grad(set_to_none=True)
    o = m(xb)
    lg = head(torch.stack([o[t] for t in task.out_steps], 1))
    lossf(lg[:, 0], yb[:, 0]).backward()
    torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
    opt.step()
m.eval()
with torch.no_grad():
    xe, ye = task.make_batch(256, np.random.default_rng(424242))
    oo = m(xe)
    acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                 == ye[:, 0]).float().mean())
out.append({"arch": "dense", "lr": LR, "seed": 1, "steps": STEPS, "acc": round(acc, 4)})
io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
print("dense@H=4096 lr=%g  acc %.3f（随机 0.0625）" % (LR, acc))
print("PROBE_OK")
