"""课程稀疏：先密后稀能不能兼顾早期收敛和后期正则。

四个 schedule（都在 eventc 上，只换中途的 K）：
  fixed16   : 全程 6.25%
  fixed256  : 全程 0.39%
  dense2sparse: 前 300 步 6.25%，后 300 步 0.39%
  sparse2dense: 反过来
"""
import io
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import models2, tasks2

torch.set_flush_denormal(True)
torch.set_num_threads(10)
B = 64
H = int(os.environ.get("H", "1024"))
TOTAL = int(os.environ.get("TOTAL", "600"))
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "0,1,2").split(","))
EVAL_N = int(os.environ.get("EVAL_N", "100"))
SWITCH = TOTAL // 2
task = tasks2.get(os.environ.get("TASK", "copy8"))
lossf = nn.CrossEntropyLoss()

SCHED = (("fixed16", None), ("fixed256", None),
         ("dense2sparse", (16, 256)), ("sparse2dense", (256, 16)))


def eval_acc(m, head, rng, n=EVAL_N):
    m.eval()
    ok = tot = 0
    with torch.no_grad():
        for _ in range(n):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    m.train()
    return ok / tot


rows = []
for tag, sw in SCHED:
    for seed in SEEDS:
        torch.manual_seed(seed)
        k0 = int(tag.replace("fixed", "")) if tag.startswith("fixed") else sw[0]
        m, _ = models2.build("eventc@%d" % k0, task.n_in, H)
        head = nn.Linear(H, task.n_classes)
        params = list(m.parameters()) + list(head.parameters())
        opt = torch.optim.Adam(params, lr=5e-4)
        rng = np.random.default_rng(1234 + seed)
        t0 = time.perf_counter()
        for step in range(1, TOTAL + 1):
            if sw is not None and step == SWITCH + 1:
                m.set_k(sw[1])
            xb, yb = task.make_batch(B, rng)
            opt.zero_grad(set_to_none=True)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            lossf(lg[:, 0], yb[:, 0]).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        secs = time.perf_counter() - t0
        acc = eval_acc(m, head, rng)
        rows.append({"sched": tag, "seed": seed, "acc": round(acc, 4), "secs": round(secs, 1)})
        print("%-13s seed=%d  acc %.4f  %.1fs" % (tag, seed, acc, secs), flush=True)
    _a = [r["acc"] for r in rows if r["sched"] == tag]
    print("  -> %-13s mean %.4f +- %.4f" % (tag, np.mean(_a), np.std(_a, ddof=1)), flush=True)

io.open("results/curriculum_%s_h%d.json" % (os.environ.get("TASK", "copy8"), H), "w",
        encoding="utf-8").write(json.dumps(
            {"H": H, "task": os.environ.get("TASK", "copy8"), "total": TOTAL,
             "switch": SWITCH, "seeds": list(SEEDS), "rows": rows},
            indent=1, ensure_ascii=False))
print("\nCURRICULUM_OK")
