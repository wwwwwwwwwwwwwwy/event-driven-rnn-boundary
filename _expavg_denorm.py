"""统计 exp_avg 里的 denormal 比例，看能不能解释 opt 那 0.713。

假设：eventc 的梯度大面积为零 → exp_avg 里大量极小值 → 落入 denormal 区间 → Adam 慢。
注意 torch.set_flush_denormal(True) 只保证运算时被冲刷，不阻止 denormal 被「存」进去。
"""
import io
import json
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2

torch.set_flush_denormal(True)
torch.set_num_threads(10)
B, H, STEPS = 64, 1024, 300
DN = 1.18e-38
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()


def run(arm, lr, seed):
    torch.manual_seed(seed)
    m, _ = models2.build(arm, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    params = list(m.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(1234 + seed)
    for _ in range(STEPS):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    tot = dn = exact0 = 0
    for st in opt.state.values():
        ea = st.get("exp_avg")
        if ea is not None:
            tot += ea.numel()
            dn += int((ea.abs() < DN).sum())
            exact0 += int((ea == 0).sum())
    return {"total": tot, "denormal": dn, "exact_zero": exact0,
            "denorm_pct": round(100.0 * dn / max(tot, 1), 3),
            "zero_pct": round(100.0 * exact0 / max(tot, 1), 3)}


rows = []
for arm, lr in (("dense", 1e-4), ("eventc@16", 5e-4)):
    vals = [run(arm, lr, s) for s in (0, 1)]
    agg = {k: float(np.mean([v[k] for v in vals])) for k in ("denorm_pct", "zero_pct")}
    rows.append({"arm": arm, **{k: round(v, 3) for k, v in agg.items()},
                 "total": int(vals[0]["total"]), "denormal": int(np.mean([v["denormal"] for v in vals]))})
    print("%-12s total %8d  denormal %8d (%.3f%%)  exact-zero %.3f%%"
          % (arm, vals[0]["total"], int(np.mean([v["denormal"] for v in vals])),
             agg["denorm_pct"], agg["zero_pct"]), flush=True)

io.open("results/expavg_denorm.json", "w", encoding="utf-8").write(
    json.dumps({"H": H, "steps": STEPS, "rows": rows}, indent=1, ensure_ascii=False))
print("\nDENORM_OK -> results/expavg_denorm.json")
