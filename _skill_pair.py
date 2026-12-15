"""通用对照脚本：复制到 .（或设 PYTHONPATH）后运行。

用法（PowerShell，在项目目录）：
  $env:TAG='facrnn'
  $env:ARMS='[["dense",1e-4],["eventc@16",5e-4],["facrnn",1e-4]]'
  $env:TASKS='["mqar4","mqar8"]'
  $py -u pair_test.py > D:\\Temp\\fac.log 2>&1

输出：results/<TAG>_test.json
  {"H":1024,"steps":600,"rows":[{"task","arm","ms","acc","params"},...]}
"""
import io
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

import models2
import tasks2

torch.set_flush_denormal(True)
torch.set_num_threads(int(os.environ.get("THREADS", "10")))

TAG = os.environ.get("TAG", "newarm")
ARMS = json.loads(os.environ.get("ARMS", '[["dense", 1e-4], ["eventc@16", 5e-4]]'))
TASKS = json.loads(os.environ.get("TASKS", '["mqar4", "mqar8"]'))
H = int(os.environ.get("H", "1024"))
B = int(os.environ.get("BATCH", "64"))
STEPS = int(os.environ.get("STEPS", "600"))
EVAL_N = int(os.environ.get("EVAL_N", "120"))
WARM = int(os.environ.get("WARM", "5"))
SEED = int(os.environ.get("SEED", "0"))

lossf = nn.CrossEntropyLoss()


def run(task, arm, lr, seed=SEED):
    torch.manual_seed(seed)
    m, _ = models2.build(arm, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    params = list(m.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(1234 + seed)
    for _ in range(WARM):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        opt.step()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    ms = (time.perf_counter() - t0) / STEPS * 1000
    m.eval()
    ok = tot = 0
    with torch.no_grad():
        for _ in range(EVAL_N):
            xb, yb = task.make_batch(B, rng)
            o = m(xb)
            lg = head(torch.stack([o[t] for t in task.out_steps], 1))
            ok += int((lg[:, 0].argmax(1) == yb[:, 0]).sum())
            tot += B
    return ms, ok / tot, sum(p.numel() for p in m.parameters())


rows = []
for tname in TASKS:
    task = tasks2.get(tname)
    for arm, lr in ARMS:
        ms, acc, npar = run(task, arm, lr)
        rows.append({"task": tname, "arm": arm, "ms": round(ms, 2),
                     "acc": round(acc, 4), "params": npar})
        print("%-6s %-12s %8.2f ms  acc %.4f  params %d"
              % (tname, arm, ms, acc, npar), flush=True)

out = os.path.join("results", TAG + "_test.json")
io.open(out, "w", encoding="utf-8").write(json.dumps(
    {"H": H, "steps": STEPS, "rows": rows}, indent=1, ensure_ascii=False))
print("\n%s_OK -> %s" % (TAG.upper(), out))
