"""24 小时实验队列。

特性（都是上一轮踩坑换来的）：
  * 逐条追加写 JSONL + fsync —— 崩溃不丢已完成结果
  * 断点续跑 —— 启动时读 JSONL，跳过已完成的 key
  * 硬预算 —— RUN_HOURS 到了就停，写 status 并退出
  * 结果自描述 —— 每个 run 记录 arch/task/H/lr/seed/params/步数/曲线/稀疏度/墙钟
  * 优先级排序 —— 先跑最便宜的校准格，保证任何时刻中断都有可用数据

用法：
  RUN_HOURS=24 THREADS=6 python runner.py
"""
import io
import json
import os
import time
import zlib

import numpy as np
import torch
import torch.nn as nn

import models2
import tasks2

OUT = "results/sweep.jsonl"
STATUS = "results/status.json"

H_LIST = [128, 256, 512, 1024]
LR_LIST = [5e-4, 1e-3, 3e-3]
SEEDS = [0, 1, 2, 3, 4]
TASKS = ["mqar4", "mqar8", "copy8", "copy16", "dmts"]
ARCHS = ["dense", "gru", "lstm", "blockdiag", "diagssm", "attn", "hopfield", "delta",
         "event@0.05", "event@0.02", "event@0.01", "event@0.005", "event@0.002"]

STEPS = {"mqar4": 800, "mqar8": 1000, "copy8": 1500, "copy16": 2000, "dmts": 1200}
BATCH = 64
EVAL_EVERY = 50


def build_jobs():
    """按代价/信息量排序：先 H=256、lr=1e-3、seed=0 的全网格（校准基线）。"""
    jobs = []

    def feasible(task, arch, H):
        # delta 的快权重记忆是 (B,H,H)，H=1024 时会到几百 MB 且单步极慢
        if arch == "delta" and H > 512:
            return False
        # attn 的注意力是 (B,heads,T,T)，copy16 的 T=33 在 H=1024 下也可行，保留
        return True

    def add(task, arch, H, lr, seed, prio):
        if not feasible(task, arch, H):
            return
        jobs.append({"task": task, "arch": arch, "H": H, "lr": lr, "seed": seed,
                     "prio": prio,
                     "key": "%s|%s|H%d|lr%g|s%d" % (task, arch, H, lr, seed)})

    # 1) 校准基线：H=256，两个 lr，seed=0
    for lr in LR_LIST:
        for task in TASKS:
            for arch in ARCHS:
                add(task, arch, 256, lr, 0, 0)
    # 2) 宽度扫描：H=128/512，lr=1e-3，seed=0
    for H in (128, 512):
        for task in TASKS:
            for arch in ARCHS:
                add(task, arch, H, 1e-3, 0, 1)
    # 3) 多种子确认：H=256，lr=1e-3，seed=1,2
    for seed in (1, 2):
        for task in TASKS:
            for arch in ARCHS:
                add(task, arch, 256, 1e-3, seed, 2)
    # 4) 全组合
    for H in H_LIST:
        for lr in LR_LIST:
            for seed in SEEDS:
                for task in TASKS:
                    for arch in ARCHS:
                        add(task, arch, H, lr, seed, 3)
    # 去重，保持顺序
    seen, uniq = set(), []
    for j in jobs:
        if j["key"] in seen:
            continue
        seen.add(j["key"])
        uniq.append(j)
    def est_cost(j):
        # 粗略代价：步数 × H² （循环 matmul 主导）；attn 额外乘 T
        base = STEPS[j["task"]] * (j["H"] ** 2)
        tlen = {"mqar4": 11, "mqar8": 19, "copy8": 17, "copy16": 33, "dmts": 16}[j["task"]]
        if j["arch"] == "attn":
            base *= (tlen / 11.0)
        if j["arch"].startswith("event"):
            base *= 0.3          # 稀疏更新理论上更便宜
        return base

    uniq.sort(key=lambda j: (j["prio"], est_cost(j)))
    return uniq


def done_keys():
    if not os.path.exists(OUT):
        return set()
    keys = set()
    with io.open(OUT, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                keys.add(json.loads(line)["key"])
            except Exception:
                continue
    return keys


def evaluate(model, head, task, n=256):
    model.eval()
    with torch.no_grad():
        x, y = task.make_batch(n, np.random.default_rng(424242))
        outs = model(x)
        feats = torch.stack([outs[t] for t in task.out_steps], dim=1)
        logits = head(feats)
        q = logits.shape[1]
        correct = torch.ones(x.shape[0], dtype=torch.bool)
        per = []
        for i in range(q):
            hit = logits[:, i].argmax(1) == y[:, i]
            correct &= hit
            per.append(float(hit.float().mean()))
    model.train()
    return float(correct.float().mean()), float(sum(per) / len(per))


def run_job(j):
    task = tasks2.get(j["task"])
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    torch.manual_seed(j["seed"])
    rng = np.random.default_rng(1000 + 97 * j["seed"] + zlib.crc32(j["key"].encode()) % 100000)

    model, fam = models2.build(j["arch"], task.n_in, j["H"])
    head = nn.Linear(j["H"], task.n_classes)
    params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in head.parameters())

    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=j["lr"])
    lossf = nn.CrossEntropyLoss()
    steps = STEPS[j["task"]]

    t0 = time.perf_counter()
    curve = []
    for step in range(1, steps + 1):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        outs = model(xb)
        feats = torch.stack([outs[t] for t in task.out_steps], dim=1)
        logits = head(feats)
        loss = sum(lossf(logits[:, i], yb[:, i]) for i in range(logits.shape[1])) / logits.shape[1]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        if step % EVAL_EVERY == 0 or step == 1:
            acc_all, acc_pos = evaluate(model, head, task)
            curve.append([step, round(acc_pos, 4), round(acc_all, 4)])
    wall = time.perf_counter() - t0

    ex = model.extra() if hasattr(model, "extra") else {}
    return {"key": j["key"], "task": j["task"], "arch": j["arch"], "fam": fam,
            "H": j["H"], "lr": j["lr"], "seed": j["seed"], "params": int(params),
            "steps": steps, "wall_s": round(wall, 1),
            "ms_per_step": round(wall / steps * 1000, 3),
            "acc_pos": curve[-1][1], "acc_all": curve[-1][2],
            "union_frac": ex.get("union_frac"), "pair_rate": ex.get("pair_rate"),
            "curve": curve, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}


def main():
    hours = float(os.environ.get("RUN_HOURS", "24"))
    t_start = time.time()
    os.makedirs("results", exist_ok=True)

    jobs = build_jobs()
    done = done_keys()
    todo = [j for j in jobs if j["key"] not in done]
    print("[runner] 总任务 %d，已完成 %d，待跑 %d，预算 %.1f h"
          % (len(jobs), len(done), len(todo), hours), flush=True)

    f = io.open(OUT, "a", encoding="utf-8")
    n_done, t_jobs = 0, 0.0
    for j in todo:
        el = time.time() - t_start
        if el > hours * 3600:
            print("[runner] 预算用尽，退出", flush=True)
            break
        try:
            r = run_job(j)
        except Exception as e:
            r = {"key": j["key"], "task": j["task"], "arch": j["arch"], "H": j["H"],
                 "lr": j["lr"], "seed": j["seed"], "error": repr(e)[:300],
                 "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
        n_done += 1
        t_jobs += r.get("wall_s", 0)
        if n_done % 5 == 0 or n_done == 1:
            avg = t_jobs / n_done
            eta_h = (len(todo) - n_done) * avg / 3600
            status = {"done_this_session": n_done, "elapsed_h": round(el / 3600, 2),
                      "avg_job_s": round(avg, 1), "eta_h": round(eta_h, 1),
                      "remaining": len(todo) - n_done,
                      "last": r.get("key"), "acc": r.get("acc_pos"),
                      "ms": r.get("ms_per_step")}
            io.open(STATUS, "w", encoding="utf-8").write(json.dumps(status, indent=1))
            print("[%5d] %-42s acc=%.3f %6.1fms  avg %.1fs  elapsed %.2fh  eta %.1fh"
                  % (n_done, r.get("key", "")[:42], r.get("acc_pos") or 0,
                     r.get("ms_per_step") or 0, avg, el / 3600, eta_h), flush=True)
    f.close()
    print("[runner] 结束：本次完成 %d 个，累计 %d"
          % (n_done, len(done_keys())), flush=True)
    print("RUNNER_OK")


if __name__ == "__main__":
    main()
