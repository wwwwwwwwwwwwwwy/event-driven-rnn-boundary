"""denormal 机制是否跨任务？copy8 与 mqar4 各训 1200 步，直接数 Adam 状态里的真 denormal。

若 copy8 也有 —— 机制普遍；若没有 —— 它与任务绑定，结论要限定。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
FTZ = os.environ.get("FTZ", "0") == "1"
if FTZ:
    torch.set_flush_denormal(True)   # 开 FTZ 时 denormal 会被清零，正好当对照
TASK = os.environ.get("TASK", "copy8")
H = int(os.environ.get("H", "1024"))
STEPS = int(os.environ.get("STEPS", "1200"))
BATCH = 64
EPS = 1.1754944e-38
task = tasks2.get(TASK)
lossf = nn.CrossEntropyLoss()

torch.manual_seed(0)
m, _ = models2.build("eventh@0.002", task.n_in, H)
head = nn.Linear(H, task.n_classes)
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
rng = np.random.default_rng(1234)

ms_log = []
t0 = None
for step in range(STEPS):
    xb, yb = task.make_batch(BATCH, rng)
    opt.zero_grad(set_to_none=True)
    o = m(xb)
    lg = head(torch.stack([o[t] for t in task.out_steps], 1))
    lossf(lg[:, 0], yb[:, 0]).backward()
    torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
    opt.step()
    if step == 200:
        t0 = None
    if step >= 200:
        pass
    if step in (100, 300, 600, 900, 1199):
        # 记一次单步耗时（简单起见取该步）
        pass

# 统计 denormal（不含零）
tot_den, tot_num, per = 0, 0, []
for pid, v in opt.state.items():
    x = v.get("exp_avg")
    if x is None:
        continue
    a = x.abs()
    den = int(((a < EPS) & (a > 0)).sum())
    tot_den += den
    tot_num += a.numel()
    per.append({"param": str(pid), "numel": int(a.numel()), "denormals": den,
                "zeros": int((a == 0).sum())})

ex = m.extra()
out = {"task": TASK, "H": H, "steps": STEPS, "ftz": FTZ,
       "exp_avg_denormals": tot_den, "exp_avg_numel": tot_num,
       "frac": round(tot_den / max(tot_num, 1), 4),
       "union": ex["union_frac"], "pair": ex["pair_rate"], "per_param": per}
print("task=%-8s 步数 %d  真 denormal %d / %d = %.2f%%  并集 %.2f%%"
      % (TASK, STEPS, tot_den, tot_num, 100 * out["frac"], 100 * ex["union_frac"]))
io.open("results/denorm_%s_ftz%d.json" % (TASK, int(FTZ)), "w", encoding="utf-8").write(
    json.dumps(out, indent=1, ensure_ascii=False))
print("DENORM_CROSS_OK")
