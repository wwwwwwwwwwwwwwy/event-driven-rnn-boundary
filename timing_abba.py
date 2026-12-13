"""同进程 ABBA 交错计时：拿走"负载漂移"这个混淆。

背景：同一配置的 dense 在两次测量里给出 52.47 与 66.60 ms/step（膨胀 27%），
原因是团队子代理在抢 CPU。所以"墙钟比 1.115×"目前不可信——必须重测。

协议：
  * 同一进程内交替跑 A B B A A B B A ...，每块固定步数，记录块耗时
  * 两臂用相同 batch / 相同步数 / 各自最优 lr
  * 逐块配对比值 ratio = ms_dense / ms_event，再对块做 bootstrap 给 CI
  * 同时报告块间 sd：若 sd 很大说明负载不稳，结论要打折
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

STEPS_PER_BLOCK = 120
N_BLOCKS = 8          # 偶数，ABBA 平衡
H = 1024
BATCH = 64


def build(arch, lr, task, seed=0):
    torch.manual_seed(seed)
    m, _ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    return m, head, opt


def run_block(m, head, opt, task, rng, steps):
    lossf = nn.CrossEntropyLoss()
    t0 = time.perf_counter()
    for _ in range(steps):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        loss = lossf(lg[:, 0], yb[:, 0])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
    return (time.perf_counter() - t0) / steps * 1000


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    task = tasks2.get("mqar4")
    arms = {
        "dense": build("dense", 1e-4, task),
        "eventx": build("eventx@0.002", 5e-4, task),
    }
    rng = np.random.default_rng(1234)

    # warmup
    for k, (m, head, opt) in arms.items():
        run_block(m, head, opt, task, rng, 20)
    print("warmup done", flush=True)

    order = ["dense", "eventx"]
    blocks = {"dense": [], "eventx": []}
    for b in range(N_BLOCKS):
        seq = order if b % 2 == 0 else order[::-1]
        for name in seq:
            m, head, opt = arms[name]
            ms = run_block(m, head, opt, task, rng, STEPS_PER_BLOCK)
            blocks[name].append(ms)
            print("[block %2d %-7s] %.2f ms/step" % (b, name, ms), flush=True)

    d = np.array(blocks["dense"])
    e = np.array(blocks["eventx"])
    ratio = d / e
    rng2 = np.random.default_rng(0)
    bs = [ratio[rng2.integers(0, len(ratio), len(ratio))].mean() for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])

    out = {
        "protocol": "same-process ABBA, %d blocks x %d steps, H=%d, batch=%d"
                    % (N_BLOCKS, STEPS_PER_BLOCK, H, BATCH),
        "dense_ms": [round(float(x), 2) for x in d],
        "event_ms": [round(float(x), 2) for x in e],
        "dense_mean": round(float(d.mean()), 2), "dense_sd": round(float(d.std(ddof=1)), 2),
        "event_mean": round(float(e.mean()), 2), "event_sd": round(float(e.std(ddof=1)), 2),
        "ratio_mean": round(float(ratio.mean()), 4),
        "ratio_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "ratio_block_sd": round(float(ratio.std(ddof=1)), 4),
        "ci_contains_1": bool(lo <= 1 <= hi),
    }
    io.open("results/timing_abba.json", "w", encoding="utf-8").write(json.dumps(out, indent=1))

    print("\n=== ABBA 交错计时（H=1024）===")
    print("  dense  %.2f ± %.2f ms/step" % (d.mean(), d.std(ddof=1)))
    print("  eventx %.2f ± %.2f ms/step" % (e.mean(), e.std(ddof=1)))
    print("  比值 dense/event = %.3f  95%% CI [%.3f, %.3f]  块间 sd %.3f"
          % (ratio.mean(), lo, hi, ratio.std(ddof=1)))
    print("  逐块比值: " + " ".join("%.2f" % x for x in ratio))
    verdict = ("CI 含 1：差值不显著" if lo <= 1 <= hi
               else ("CI 不含 1 且比值 > 1：event 更快"
                     if lo > 1 else
                     "CI 不含 1 且比值 < 1：event 更慢（负结果）"))
    print("  → %s" % verdict)
    print("wrote results/timing_abba.json")
    print("TIMING_OK")


if __name__ == "__main__":
    main()
