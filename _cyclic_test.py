"""静态分块轮转 vs 动态选择：eventc 的算子数约为 eventt 的三分之一。

eventc@16 的并集是 6.25%，和 eventt 的 ~5.5% 可比。
如果「动态选择」就是 sparsity tax 的全部来源，eventc 应该明显快。
"""
import io
import json
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2

torch.set_flush_denormal(True)
B, STEPS, ROUNDS = 64, 30, 3
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()

ARMS = (("dense", 1e-4), ("eventc@8", 5e-4), ("eventc@16", 5e-4),
        ("eventc@32", 5e-4), ("eventt@0.002", 5e-4))


def run(m, head, opt, rng, steps):
    params = list(m.parameters()) + list(head.parameters())
    w0, c0 = time.perf_counter(), time.process_time()
    for _ in range(steps):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return ((time.perf_counter() - w0) / steps * 1000,
            (time.process_time() - c0) / steps * 1000)


out = {"batch": B, "steps": STEPS, "rounds": ROUNDS, "rows": []}
for H in (1024, 2048):
    for nt in (10,):
        torch.set_num_threads(nt)
        rec = {}
        for arm, lr in ARMS:
            torch.manual_seed(0)
            kw = {"record": True} if arm.startswith("eventt") else {}
            m, _ = models2.build(arm, task.n_in, H, **kw)
            head = nn.Linear(H, task.n_classes)
            opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
            rng = np.random.default_rng(1234)
            for _ in range(20):
                run(m, head, opt, rng, 5)
            ws = [run(m, head, opt, rng, STEPS) for _ in range(ROUNDS)]
            ex = m.extra() if hasattr(m, "extra") else {}
            rec[arm] = {"wall": round(float(np.median([w for w, _ in ws])), 2),
                        "cpu": round(float(np.median([c for _, c in ws])), 2),
                        "union": ex.get("union_frac")}
        d = rec["dense"]
        row = {"H": H, "threads": nt, "arms": rec,
               "ratio": {k: round(d["wall"] / v["wall"], 3) for k, v in rec.items() if k != "dense"}}
        out["rows"].append(row)
        print("H=%-5d thr=%-2d dense %.1f | " % (H, nt, d["wall"]) +
              "  ".join("%s %.1f(%.3f,u=%.2f)" % (k.split("@")[0] + "@" + k.split("@")[1],
                                                  rec[k]["wall"], row["ratio"][k],
                                                  rec[k]["union"] or 0)
                        for k, _ in ARMS if k != "dense"), flush=True)

io.open("results/cyclic_vs_dynamic.json", "w", encoding="utf-8").write(
    json.dumps(out, indent=1, ensure_ascii=False))
print("\nCYCLIC_OK -> results/cyclic_vs_dynamic.json")
