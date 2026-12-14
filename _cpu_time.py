"""用进程 CPU 时间绕开宿主抢占。

墙钟会被别的进程抢走，但 time.process_time() 只统计本进程所有线程的 CPU 时间。
宿主停顿（本进程被换出）不影响它，只影响墙钟。

同时报两个比值，用来判断：
- 若 cpu 比值稳定而 wall 比值乱跳 -> 宿主污染的是墙钟，之前的噪声有了出口
- 若 cpu 比值也乱跳           -> 污染在进程内部（fork-join 自旋），换指标也救不了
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
B, STEPS, ROUNDS = 64, 30, 3
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()


def build(arm, lr, seed=0, H=1024):
    torch.manual_seed(seed)
    kw = {"record": True} if arm.startswith("event") else {}
    m, _ = models2.build(arm, task.n_in, H, **kw)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    return m, head, opt


def run(m, head, opt, rng, steps):
    params = list(m.parameters()) + list(head.parameters())
    w0 = time.perf_counter()
    c0 = time.process_time()
    for _ in range(steps):
        xb, yb = task.make_batch(B, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    w = (time.perf_counter() - w0) / steps * 1000
    c = (time.process_time() - c0) / steps * 1000
    return w, c


rows = []
for H in (1024, 2048):
    for nt in (1, 4, 10):
        torch.set_num_threads(nt)
        rec = {}
        for arm, lr in (("dense", 1e-4), ("eventt@0.002", 5e-4)):
            torch.manual_seed(int(os.environ.get("SEEDW", "0")))
            m, head, opt = build(arm, lr, H=H)
            rng = np.random.default_rng(int(os.environ.get("SEED", "1234")))
            for _ in range(20):
                run(m, head, opt, rng, 5)
            ws, cs = [], []
            for _ in range(ROUNDS):
                w, c = run(m, head, opt, rng, STEPS)
                ws.append(w)
                cs.append(c)
            ex = m.extra()
            rec[arm] = {"wall_p50": round(float(np.median(ws)), 2),
                        "wall_min": round(float(min(ws)), 2),
                        "cpu_p50": round(float(np.median(cs)), 2),
                        "cpu_min": round(float(min(cs)), 2),
                        "union": round(ex["union_frac"], 5) if getattr(m, "record", False) else None}
        d, e = rec["dense"], rec["eventt@0.002"]
        rows.append({"H": H, "threads": nt, "dense": d, "event": e,
                     "ratio_wall": round(d["wall_p50"] / e["wall_p50"], 3),
                     "ratio_cpu": round(d["cpu_p50"] / e["cpu_p50"], 3)})
        print("H=%-5d thr=%-3d  wall %6.1f/%6.1f = %.3f   cpu %6.1f/%6.1f = %.3f   union %.2f%%"
              % (H, nt, d["wall_p50"], e["wall_p50"], d["wall_p50"] / e["wall_p50"],
                 d["cpu_p50"], e["cpu_p50"], d["cpu_p50"] / e["cpu_p50"],
                 100 * (e["union"] or 0)), flush=True)

io.open(os.environ.get("OUT", "results/cpu_time_threads.json"), "w", encoding="utf-8").write(json.dumps(
    {"batch": B, "steps_per_round": STEPS, "rounds": ROUNDS, "rows": rows},
    indent=1, ensure_ascii=False))
print("\nCPU_TIME_OK -> results/cpu_time_threads.json")
