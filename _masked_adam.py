"""masked Adam：只更新梯度非零的元素，验证 opt 是不是 eventc 慢的真因。

严格跳过会改变语义（exp_avg 对零梯度不再衰减），所以同时报 acc。
三个臂：dense + 标准 Adam、eventc@16 + 标准 Adam、eventc@16 + masked Adam。
"""
import io
import json
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2

torch.set_flush_denormal(True)
torch.set_num_threads(10)
B, H, STEPS = 64, 1024, 300
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
B1, B2, EPS = 0.9, 0.999, 1e-8


@torch.no_grad()
def masked_adam_step(opt, lr):
    """只碰非零梯度所在的元素。返回被更新的元素占比。"""
    tot = nz = 0
    for group in opt.param_groups:
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            tot += g.numel()
            mask = g != 0
            nz += int(mask.sum())
            if not bool(mask.any()):
                continue
            st = opt.state[p]
            if len(st) == 0:
                st["step"] = 0
                st["exp_avg"] = torch.zeros_like(p)
                st["exp_avg_sq"] = torch.zeros_like(p)
            st["step"] += 1
            t = st["step"]
            ea, eas = st["exp_avg"], st["exp_avg_sq"]
            gm = g[mask]
            ea[mask] = ea[mask] * B1 + gm * (1 - B1)
            eas[mask] = eas[mask] * B2 + gm * gm * (1 - B2)
            step_size = lr * (1 - B2 ** t) ** 0.5 / (1 - B1 ** t)
            p[mask] -= step_size * ea[mask] / (eas[mask].sqrt() + EPS)
    return nz / max(tot, 1)


def bench(arm, lr, seed, use_masked):
    torch.manual_seed(seed)
    m, _ = models2.build(arm, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    params = list(m.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(1234 + seed)
    for _ in range(5):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        opt.step()
    t0 = time.perf_counter()
    nz = 0.0
    for _ in range(STEPS):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if use_masked:
            nz += masked_adam_step(opt, lr)
        else:
            opt.step()
    ms = (time.perf_counter() - t0) / STEPS * 1000
    m.eval()
    ok = tot = 0
    with torch.no_grad():
        for _ in range(80):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    return ms, ok / tot, (nz / STEPS if use_masked else None)


CASES = (("dense", 1e-4, False), ("eventc@16", 5e-4, False), ("eventc@16", 5e-4, True))
res = {}
for arm, lr, mk in CASES:
    vals = [bench(arm, lr, s, mk) for s in (0, 1)]
    key = arm + ("+masked" if mk else "")
    ms = float(np.median([v[0] for v in vals]))
    acc = float(np.mean([v[1] for v in vals]))
    nzf = vals[0][2]
    res[key] = {"ms": round(ms, 2), "acc": round(acc, 4), "nonzero_frac": None if nzf is None else round(nzf, 6)}
    print("%-18s %.2f ms  acc %.4f  %s" % (key, ms, acc,
          "" if nzf is None else "非零梯度占 %.2f%%" % (100 * nzf)), flush=True)

d = res["dense"]["ms"]
print()
for k in ("eventc@16", "eventc@16+masked"):
    print("%-18s ratio %.3f" % (k, d / res[k]["ms"]))

io.open("results/masked_adam.json", "w", encoding="utf-8").write(json.dumps(
    {"H": H, "B": B, "steps": STEPS, "rows": res}, indent=1, ensure_ascii=False))
print("\nMASKED_OK -> results/masked_adam.json")
