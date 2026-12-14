"""四方对照：算子数 vs 有无标量提取，各占多少。

dense | eventn (9 算子 + .item()) | eventm (9 算子, 无 .item()) | eventt (19 算子, 无 .item())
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

ARMS = (("dense", 1e-4), ("eventn@0.002", 5e-4), ("eventm@0.002", 5e-4), ("eventt@0.002", 5e-4))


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
    for nt in (4, 10):
        torch.set_num_threads(nt)
        rec = {}
        for arm, lr in ARMS:
            torch.manual_seed(0)
            m, _ = models2.build(arm, task.n_in, H)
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
               "ratio": {k: round(d["wall"] / v["wall"], 3) for k, v in rec.items() if k != "dense"},
               "ratio_cpu": {k: round(d["cpu"] / v["cpu"], 3) for k, v in rec.items() if k != "dense"}}
        out["rows"].append(row)
        print("H=%-5d thr=%-2d | " % (H, nt) +
              "  ".join("%s %.1f(%.3f)" % (k.split("@")[0], rec[k]["wall"], row["ratio"].get(k, 1.0))
                        for k, _ in ARMS), flush=True)

io.open("results/mean_vs_bins.json", "w", encoding="utf-8").write(
    json.dumps(out, indent=1, ensure_ascii=False))
print("\nMEAN_OK -> results/mean_vs_bins.json")
