"""denormal 随训练步数的增长曲线：它是饱和还是继续涨？

不用计时（只看 Adam 状态里的次正规数），所以 Blender 抢占也不影响结论。
每 SAMPLE_EVERY 步统计一次所有参数 exp_avg 的真 denormal（排除零）。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

TASK = os.environ.get("TASK", "copy8")
H = int(os.environ.get("H", "1024"))
STEPS = int(os.environ.get("STEPS", "2400"))
SAMPLE_EVERY = int(os.environ.get("SAMPLE_EVERY", "300"))
BATCH = 64
EPS = 1.1754944e-38
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
task = tasks2.get(TASK)
lossf = nn.CrossEntropyLoss()

torch.manual_seed(0)
m, _ = models2.build("eventh@0.002", task.n_in, H)
head = nn.Linear(H, task.n_classes)
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
rng = np.random.default_rng(1234)


def count_denorm():
    den = num = 0
    for v in opt.state.values():
        x = v.get("exp_avg")
        if x is None:
            continue
        a = x.abs()
        den += int(((a < EPS) & (a > 0)).sum())
        num += a.numel()
    return den, num


rows = []
for step in range(1, STEPS + 1):
    xb, yb = task.make_batch(BATCH, rng)
    opt.zero_grad(set_to_none=True)
    o = m(xb)
    lg = head(torch.stack([o[t] for t in task.out_steps], 1))
    lossf(lg[:, 0], yb[:, 0]).backward()
    torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
    opt.step()
    if step % SAMPLE_EVERY == 0:
        d, n = count_denorm()
        rows.append({"step": step, "denorm": d, "numel": n, "frac": round(d / max(n, 1), 5)})
        print("  step %4d  denormal %7d / %7d = %5.2f%%"
              % (step, d, n, 100 * d / max(n, 1)), flush=True)

io.open("results/denorm_growth_%s_s%d.json" % (TASK, SAMPLE_EVERY), "w", encoding="utf-8").write(
    json.dumps({"task": TASK, "H": H, "ftz": False, "rows": rows}, indent=1, ensure_ascii=False))
print("DENORM_GROWTH_OK")
