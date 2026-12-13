"""H=4096 事件臂再跑一个 seed（960 步，与 ABBA 同协议），看 0.301 是否可复现。"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, STEPS, BATCH, SEED = 4096, 960, 64, int(os.environ.get("SEED", "2"))
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
task = tasks2.get("mqar4")
PATH = "results/acc_h4096_eventb_seeds.json"

torch.manual_seed(SEED)
m, _ = models2.build("eventb@0.002", task.n_in, H)
head = nn.Linear(H, task.n_classes)
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
lossf = nn.CrossEntropyLoss()
rng = np.random.default_rng(1234 + SEED)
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
    acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1) == ye[:, 0]).float().mean())
ex = m.extra()
out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
out.append({"arch": "eventb@0.002", "H": H, "seed": SEED, "steps": STEPS,
            "acc": round(acc, 4), "union": round(float(ex["union_frac"]), 4)})
io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
print("eventb@H=4096 seed=%d acc=%.3f 并集=%.2f%%" % (SEED, acc, 100 * ex["union_frac"]))
print("EVENTB_SEED_OK")
