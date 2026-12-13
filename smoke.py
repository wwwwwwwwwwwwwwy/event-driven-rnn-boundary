"""烟测：ESU 能不能学？稀疏度会不会自己长出来？每步到底快不快？

三件事一次测完：
  1. 能否学习（loss 下降、准确率超过机会线）
  2. 稀疏度（活跃比例）是否落在有收益的区间（微基准说 5%~10% 时 H=512 有 3.5×）
  3. 实际每步墙钟 vs 稠密对照
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

import esu


def evaluate(model, task, rng, n=256):
    model.eval()
    with torch.no_grad():
        x, y = task.make_batch(n, rng)
        outs = model(x)
        logits = model.W_out(outs[-1])
        acc = float((logits.argmax(1) == y).float().mean())
    model.train()
    return acc


def run(kind, task, H, steps, lr, batch=64, seed=0, threads=6):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    model = esu.build(kind, task.n_in, task.n_classes, H)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    t0 = time.perf_counter()
    hist = []
    for step in range(1, steps + 1):
        xb, yb = task.make_batch(batch, rng)
        opt.zero_grad(set_to_none=True)
        outs = model(xb)
        loss = lossf(model.W_out(outs[-1]), yb)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 1:
            acc = evaluate(model, task, np.random.default_rng(424242))
            hist.append([step, round(float(loss.detach()), 4), round(acc, 4),
                         round(getattr(model, "last_frac", 1.0), 4)])
    total = time.perf_counter() - t0
    return {"kind": kind, "H": H, "steps": steps, "lr": lr,
            "final_acc": hist[-1][2], "final_loss": hist[-1][1],
            "active_frac": hist[-1][3],
            "ms_per_step": round(total / steps * 1000, 3),
            "curve": hist}


def main():
    task = esu.MQAR()
    print("任务 %s  seq_len=%d  n_in=%d  机会线=%.4f"
          % (task.name, task.seq_len, task.n_in, 1.0 / task.n_classes))
    rows = []
    for kind in ("dense", "event"):
        r = run(kind, task, H=256, steps=400, lr=3e-3)
        rows.append(r)
        print("[%-5s] acc %.3f  loss %.3f  活跃 %.1f%%  %.3f ms/step  曲线 %s"
              % (r["kind"], r["final_acc"], r["final_loss"], 100 * r["active_frac"],
                 r["ms_per_step"], " ".join("%.2f" % h[2] for h in r["curve"][:8])))
    sp = rows[0]["ms_per_step"] / rows[1]["ms_per_step"]
    print("\n每步加速 dense/event = %.2f×（微基准 H=256@5%% 预期 1.7×）" % sp)
    os.makedirs("results", exist_ok=True)
    json.dump({"task": task.name, "rows": rows}, open("results/smoke_mqar.json", "w"), indent=1)
    print("wrote results/smoke_mqar.json")
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
