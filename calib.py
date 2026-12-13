"""逐臂学习率校准 + 极端稀疏下的学习能力测试。

两件事：
  A. 稠密基线在 MQAR 上到底需要什么 lr / 多少步？（不校准就没法比，这是上一轮的纪律 #1）
  B. EventRNN 在并集稀疏度 5%~20% 的区间能不能学？对应该区间每样本放电率 0.1%~0.3%。

输出 results/calib.json，并打印一张能直接看的表。
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

import esu


def evaluate(model, task, n=256):
    model.eval()
    with torch.no_grad():
        x, y = task.make_batch(n, np.random.default_rng(424242))
        logits = model.W_out(model(x)[-1])
        return float((logits.argmax(1) == y).float().mean())


def run(task, kind, H, lr, steps, batch=64, seed=0, **kw):
    torch.set_num_threads(6)
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    model = esu.build(kind, task.n_in, task.n_classes, H, **kw)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    t0 = time.perf_counter()
    accs = []
    for step in range(1, steps + 1):
        xb, yb = task.make_batch(batch, rng)
        opt.zero_grad(set_to_none=True)
        loss = lossf(model.W_out(model(xb)[-1]), yb)
        loss.backward()
        opt.step()
        if step % max(1, steps // 4) == 0 or step == 1:
            accs.append(round(evaluate(model, task), 4))
    ms = (time.perf_counter() - t0) / steps * 1000
    return {"kind": kind, "H": H, "lr": lr, "steps": steps,
            "acc": accs[-1], "acc_curve": accs,
            "union_frac": round(getattr(model, "last_frac", 1.0), 4),
            "pair_rate": round(getattr(model, "last_pair", 1.0), 5),
            "ms_per_step": round(ms, 3)}


def main():
    task = esu.MQAR()
    print("任务 %s seq_len=%d n_in=%d chance=%.4f\n"
          % (task.name, task.seq_len, task.n_in, 1.0 / task.n_classes))
    rows = []

    print("=== A. 稠密基线学习率校准（H=256, 800 步）===")
    for lr in (1e-3, 3e-3, 1e-2):
        r = run(task, "dense", 256, lr, 800)
        rows.append(r)
        print("  lr=%-6g acc %.3f  %.2f ms/step  %s"
              % (lr, r["acc"], r["ms_per_step"], r["acc_curve"]), flush=True)

    print("\n=== B. EventRNN：极端稀疏下的学习（H=512, lr=1e-3 = 稠密最优）===")
    for f in (0.02, 0.01, 0.005, 0.002):
        r = run(task, "event", 512, 1e-3, 800, f_target=f)
        rows.append(r)
        print("  f_target=%-6g 每对放电 %.2f%%  并集 %.1f%%  acc %.3f  %.2f ms/step  %s"
              % (f, 100 * r["pair_rate"], 100 * r["union_frac"], r["acc"],
                 r["ms_per_step"], r["acc_curve"]),
              flush=True)

    os.makedirs("results", exist_ok=True)
    json.dump({"task": task.name, "rows": rows}, open("results/calib.json", "w"), indent=1)
    print("\nwrote results/calib.json")
    print("CALIB_OK")


if __name__ == "__main__":
    main()
