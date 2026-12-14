"""TorchScript 对训练步是普遍变慢，还是只针对 eventt？

dense 也 script 化一遍，三方对比：eager dense / script dense / script eventt。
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


def build_pair(arm, lr, H, script=False):
    torch.manual_seed(0)
    m, _ = models2.build(arm, task.n_in, H)
    if script:
        m = torch.jit.script(m)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    return m, head, opt


def run(m, head, opt, rng, steps, script=False):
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


rows = []
for H in (1024, 2048):
    torch.set_num_threads(10)
    res = {}
    cases = [("dense_eager", "dense", 1e-4, False),
             ("dense_script", "dense", 1e-4, True),
             ("event_eager", "eventt@0.002", 5e-4, False),
             ("event_script", "eventt@0.002", 5e-4, True)]
    for tag, arm, lr, sc in cases:
        try:
            m, head, opt = build_pair(arm, lr, H, script=sc)
            rng = np.random.default_rng(1234)
            for _ in range(20):
                run(m, head, opt, rng, 5, sc)
            ws = [run(m, head, opt, rng, STEPS, sc) for _ in range(ROUNDS)]
            res[tag] = (float(np.median([w for w, _ in ws])), float(np.median([c for _, c in ws])))
            print("H=%-5d %-13s wall %7.2f  cpu %7.2f" % (H, tag, res[tag][0], res[tag][1]), flush=True)
        except Exception as e:
            print("H=%-5d %-13s FAILED: %s" % (H, tag, str(e)[:160]), flush=True)
    if "dense_script" in res and "dense_eager" in res:
        print("     -> dense 自己 script 化: wall %.3f 倍  cpu %.3f 倍"
              % (res["dense_eager"][0] / res["dense_script"][0],
                 res["dense_eager"][1] / res["dense_script"][1]), flush=True)
    rows.append({"H": H, **{k: {"wall": v[0], "cpu": v[1]} for k, v in res.items()}})

io.open("results/jit_dense_control.json", "w", encoding="utf-8").write(
    json.dumps(rows, indent=1, ensure_ascii=False))
print("\nJIT_DENSE_OK")
