"""TorchScript 能不能把训练步也加速：dense / eventt-eager / eventt-script 三方对比。

同时报墙钟和进程 CPU 时间（§4v 的两个指标），并记录并集。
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


def make(arm, lr, H, script=False):
    torch.manual_seed(0)
    m, _ = models2.build(arm, task.n_in, H)
    if script:
        m = torch.jit.script(m)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    return m, head, opt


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
        for tag, arm, lr, sc in (("dense", "dense", 1e-4, False),
                                 ("eager", "eventt@0.002", 5e-4, False),
                                 ("script", "eventt@0.002", 5e-4, True)):
            m, head, opt = make(arm, lr, H, script=sc)
            rng = np.random.default_rng(1234)
            for _ in range(20):
                run(m, head, opt, rng, 5)
            ws, cs = [], []
            for _ in range(ROUNDS):
                w, c = run(m, head, opt, rng, STEPS)
                ws.append(w)
                cs.append(c)
            rec[tag] = {"wall": round(float(np.median(ws)), 2),
                        "cpu": round(float(np.median(cs)), 2)}
        d = rec["dense"]
        row = {"H": H, "threads": nt, **{k: rec[k] for k in ("dense", "eager", "script")},
               "ratio_eager_wall": round(d["wall"] / rec["eager"]["wall"], 3),
               "ratio_script_wall": round(d["wall"] / rec["script"]["wall"], 3),
               "ratio_eager_cpu": round(d["cpu"] / rec["eager"]["cpu"], 3),
               "ratio_script_cpu": round(d["cpu"] / rec["script"]["cpu"], 3)}
        out["rows"].append(row)
        print("H=%-5d thr=%-2d  wall dense %.1f  eager %.1f  script %.1f  |  ratio eager %.3f  script %.3f"
              % (H, nt, d["wall"], rec["eager"]["wall"], rec["script"]["wall"],
                 row["ratio_eager_wall"], row["ratio_script_wall"]), flush=True)
        print("                      cpu  dense %.1f  eager %.1f  script %.1f  |  ratio eager %.3f  script %.3f"
              % (d["cpu"], rec["eager"]["cpu"], rec["script"]["cpu"],
                 row["ratio_eager_cpu"], row["ratio_script_cpu"]), flush=True)

io.open("results/jit_train.json", "w", encoding="utf-8").write(
    json.dumps(out, indent=1, ensure_ascii=False))
print("\nJIT_TRAIN_OK -> results/jit_train.json")
