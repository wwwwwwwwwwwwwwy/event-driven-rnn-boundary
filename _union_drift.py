"""核实：eventt 的 union 在 900 步内到底坍缩多少（首末 vs 块间 CV）。"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H = int(os.environ.get("H", "1024"))
STEPS = int(os.environ.get("STEPS", "900"))
LR, BATCH = 5e-4, 64
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
torch.set_flush_denormal(True)
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
rows = []

for seed in (0, 1, 2):
    torch.manual_seed(seed)
    m, _ = models2.build("eventt@0.002", task.n_in, H, record=True)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=LR)
    rng = np.random.default_rng(7 + seed)
    us = []
    for _ in range(STEPS):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        us.append(float(m.extra()["union_frac"]))
    u = np.array(us[50:])
    nb = len(u) // 100
    blk = np.array([u[i * 100:(i + 1) * 100].mean() for i in range(nb)])
    rows.append({"seed": seed, "first": round(float(u[:100].mean()), 4),
                 "last": round(float(u[-100:].mean()), 4),
                 "min_blk": round(float(blk.min()), 4), "max_blk": round(float(blk.max()), 4),
                 "blocks": [round(float(x), 4) for x in blk]})
    print("seed%d  首块 %.2f%%  末块 %.2f%%  块范围 %.2f~%.2f%%"
          % (seed, 100 * rows[-1]["first"], 100 * rows[-1]["last"],
             100 * rows[-1]["min_blk"], 100 * rows[-1]["max_blk"]), flush=True)

io.open("results/union_drift_h%d.json" % H, "w", encoding="utf-8").write(
    json.dumps(rows, indent=1, ensure_ascii=False))
r0, r1 = np.mean([r["first"] for r in rows]), np.mean([r["last"] for r in rows])
print("\n平均：首 %.2f%% → 末 %.2f%%（%.0f%%）"
      % (100 * r0, 100 * r1, 100 * (r1 / r0 - 1)))
print("块间最低 %.2f%% / 最高 %.2f%%"
      % (100 * np.mean([r["min_blk"] for r in rows]), 100 * np.mean([r["max_blk"] for r in rows])))
print("UNION_DRIFT_OK")
