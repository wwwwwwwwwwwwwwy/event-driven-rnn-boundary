"""models3 的微基准 + 400 步烟测（唯一产物：results/models3_smoke.json）。

两部分：
  A. 微基准：H=256/512，B=64，T=11（mqar4），fwd+bwd 每步墙钟，
     dense / event@0.002 / hybrid / block@G（G=4,8,16,32）对比。
  B. 烟测：mqar4，H=256，B=64，400 步，lr=1e-3，seed=0，
     dense / hybrid / block@8,16,32；记录 params/acc/ms_per_step/union_frac。

纪律（来自 captain 的环境约束）：
  * THREADS=2，torch.set_num_threads(2)——训练队列正占 6 线程；
  * 单个训练 run 不超过 2000 步（本文件每个 run 400 步）；
  * 只读 models2 / runner / sweep.jsonl，不写它们。

用法：
    THREADS=2 python _bench3.py                # 全部
    THREADS=2 python _bench3.py --bench-only
    THREADS=2 python _bench3.py --smoke-only
"""
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import models2
import models3
import tasks2

OUT = "results/models3_smoke.json"
THREADS = int(os.environ.get("THREADS", "2"))
torch.set_num_threads(THREADS)


# --------------------------------------------------------------------------- #
# A. 微基准
# --------------------------------------------------------------------------- #
def _build(name, n_in, H):
    if name.startswith("dense") or name.startswith("event"):
        return models2.build(name, n_in, H)
    return models3.build(name, n_in, H)


def bench_step(name, task, H, B=64, iters=15, warmup=5, seed=0, lr=1e-3):
    """单架构单步墙钟（ms）。不含 opt.step / eval，只看 fwd+bwd。

    注意：本机有 6 线程训练队列在跑，单次 median 会被别的进程污染到 ±40%。
    正式对比请用 run_bench()（交错采样 + 取最小值），本函数只用于零散探测。
    """
    torch.manual_seed(seed)
    model, fam = _build(name, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=lr)
    lossf = nn.CrossEntropyLoss()
    xb, yb = task.make_batch(B, np.random.default_rng(7))
    model.train()

    def one():
        opt.zero_grad(set_to_none=True)
        outs = model(xb)
        feats = torch.stack([outs[t] for t in task.out_steps], dim=1)
        logits = head(feats)
        loss = sum(lossf(logits[:, i], yb[:, i])
                   for i in range(logits.shape[1])) / logits.shape[1]
        loss.backward()

    for _ in range(warmup):
        one()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        one()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ms = statistics.median(ts)
    ex = model.extra() if hasattr(model, "extra") else {}
    return {"arch": name, "fam": fam, "H": H, "B": B, "ms": round(ms, 3),
            "params": sum(p.numel() for p in model.parameters()),
            "union_frac": ex.get("union_frac"),
            "pair_rate": ex.get("pair_rate")}


def bench_group(names, task, H, B=64, passes=11, seed=0, lr=1e-3):
    """交错采样：每轮把所有架构各跑一次，最后每架构取最小值。

    取 min 而不是 median，是因为外部 6 线程队列会让 median 抬到 1.4x；
    min 近似"无干扰时的一步"，比较架构之间的相对代价仍然公平（同一轮同条件）。
    同时报告 p50，两者都进 JSON。
    """
    lossf = nn.CrossEntropyLoss()
    xb, yb = task.make_batch(B, np.random.default_rng(7))
    built = {}
    for name in names:
        torch.manual_seed(seed)
        m, fam = _build(name, task.n_in, H)
        head = nn.Linear(H, task.n_classes)
        opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
        m.train()
        built[name] = (m, head, opt, fam)

    def one(name):
        m, head, opt, _ = built[name]
        opt.zero_grad(set_to_none=True)
        outs = m(xb)
        feats = torch.stack([outs[t] for t in task.out_steps], dim=1)
        logits = head(feats)
        loss = sum(lossf(logits[:, i], yb[:, i])
                   for i in range(logits.shape[1])) / logits.shape[1]
        loss.backward()

    for _ in range(3):                      # 预热
        for name in names:
            one(name)
    samples = {name: [] for name in names}
    for _ in range(passes):
        for name in names:
            t0 = time.perf_counter()
            one(name)
            samples[name].append((time.perf_counter() - t0) * 1000.0)

    out = {}
    for name in names:
        m, _, _, fam = built[name]
        ex = m.extra() if hasattr(m, "extra") else {}
        ts = sorted(samples[name])
        out[name] = {"arch": name, "fam": fam, "H": H, "B": B,
                     "ms": round(ts[0], 3),
                     "ms_p50": round(statistics.median(ts), 3),
                     "ms_max": round(ts[-1], 3),
                     "params": sum(p.numel() for p in m.parameters()),
                     "union_frac": ex.get("union_frac"),
                     "pair_rate": ex.get("pair_rate")}
    return out


def theory_ratio(name, H, union):
    """理论 MAC 比（相对 dense 的 B*H*H）：用来解释实测比。"""
    if union is None:
        return None
    base = float(H * H)
    if name.startswith("dense"):
        return 1.0
    if name.startswith("hybrid"):
        r = max(1, H // 16)
        D = max(1, H - 2 * r)
        return round((2 * H * r + union * H * D) / base, 4)
    # event / block：成本 ∝ B*k*H
    return round(union, 4)


def run_bench():
    task = tasks2.get("mqar4")
    # block 用"固定 Kg=2 块、G 决定稀疏度"的扫法：union = 2/G，理论比 2/G，
    # 这样才能看出块数 G 对墙钟的影响（同 union 下改 G 只会改 saliency 开销）。
    names = ["dense", "event@0.002", "hybrid",
             "block@4f0.5", "block@8f0.25", "block@16f0.125", "block@32f0.0625"]
    rows = []
    print("\n=== A. 微基准（mqar4, T=%d, B=64, fwd+bwd, threads=%d）==="
          % (task.seq_len, THREADS))
    print("交错采样 11 轮取最小值 + p50（外部 6 线程训练队列会让单次 median 抬到 1.4x）")
    print("%5s %-18s %6s %8s %9s %9s %10s %9s"
          % ("H", "arch", "params", "union", "min ms", "p50 ms", "vs dense", "理论比"))
    for H in (256, 512, 1024):
        res = bench_group(names, task, H)
        base = res["dense"]["ms"]
        for name in names:
            r = res[name]
            r["ratio_vs_dense"] = round(r["ms"] / base, 3)
            r["ratio_p50_vs_dense"] = round(r["ms_p50"] / base, 3)
            r["theory_ratio"] = theory_ratio(name, H, r["union_frac"])
            rows.append(r)
            print("%5d %-18s %6d %8s %9.3f %9.3f %10s %9s"
                  % (H, name, r["params"], r["union_frac"], r["ms"], r["ms_p50"],
                     r["ratio_vs_dense"], r["theory_ratio"]), flush=True)
    return {"task": task.name, "T": task.seq_len, "B": 64, "threads": THREADS,
            "passes": 9, "H_list": [256, 512, 1024],
            "note": ("交错采样 9 轮取最小值；只算 fwd+bwd，不含 opt.step；"
                     "ratio_vs_dense<1 才是省时间；理论比 = 稀疏更新相对 B*H*H 的 MAC 比；"
                     "H=1024 是额外观测（队长的 sweep 会跑到 H=1024）"),
            "rows": rows}


# --------------------------------------------------------------------------- #
# B. 400 步烟测
# --------------------------------------------------------------------------- #
def evaluate(model, head, task, n=256, seed=424242):
    model.eval()
    with torch.no_grad():
        x, y = task.make_batch(n, np.random.default_rng(seed))
        outs = model(x)
        feats = torch.stack([outs[t] for t in task.out_steps], dim=1)
        logits = head(feats)
        correct = torch.ones(x.shape[0], dtype=torch.bool)
        per = []
        for i in range(logits.shape[1]):
            hit = logits[:, i].argmax(1) == y[:, i]
            correct &= hit
            per.append(float(hit.float().mean()))
    model.train()
    return float(correct.float().mean()), float(sum(per) / len(per))


def run_one(name, task, H, steps=400, lr=1e-3, B=64, seed=0, eval_every=50):
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + 97 * seed)
    model, fam = _build(name, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    params = sum(p.numel() for p in model.parameters()) + \
        sum(p.numel() for p in head.parameters())
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=lr)
    lossf = nn.CrossEntropyLoss()

    curve, t_train = [], 0.0
    for step in range(1, steps + 1):
        xb, yb = task.make_batch(B, rng)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        outs = model(xb)
        feats = torch.stack([outs[t] for t in task.out_steps], dim=1)
        logits = head(feats)
        loss = sum(lossf(logits[:, i], yb[:, i])
                   for i in range(logits.shape[1])) / logits.shape[1]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        t_train += time.perf_counter() - t0
        if step % eval_every == 0 or step == 1:
            acc_all, acc_pos = evaluate(model, head, task)
            curve.append([step, round(acc_pos, 4), round(acc_all, 4),
                          round(float(loss.detach()), 4)])
    ex = model.extra() if hasattr(model, "extra") else {}
    return {"arch": name, "fam": fam, "H": H, "B": B, "steps": steps, "lr": lr,
            "seed": seed, "params": int(params),
            "acc": curve[-1][1], "acc_all": curve[-1][2],
            "ms_per_step": round(t_train / steps * 1000, 3),
            "union_frac": ex.get("union_frac"), "pair_rate": ex.get("pair_rate"),
            "curve": curve}


def run_smoke():
    task = tasks2.get("mqar4")
    # 5 个 run × 400 步 = 2000 步（守住队长给的 2000 步预算）
    # event@0.002 用 models2 当前版本（23:14 修过 h 持久化），是"同 union 的现行基线"
    names = ["dense", "event@0.002", "hybrid@0.002",
             "block@8f0.25", "block@32f0.0625"]
    rows = []
    print("\n=== B. 400 步烟测（mqar4, H=256, B=64, lr=1e-3, seed=0, threads=%d）==="
          % THREADS)
    print("机会线 acc=%.4f（1/%d）；params 含读出层 Linear(H,n_classes)" % (1.0 / task.n_classes, task.n_classes))
    print("%-18s %7s %7s %7s %11s %9s %9s  %s"
          % ("arch", "params", "acc", "acc_all", "ms/step", "union", "pair", "acc@50/100/200/400"))
    for name in names:
        t0 = time.perf_counter()
        r = run_one(name, task, 256)
        r["wall_s"] = round(time.perf_counter() - t0, 1)
        rows.append(r)
        c = {c[0]: c[1] for c in r["curve"]}
        print("%-18s %7d %7.3f %7.3f %11.2f %9.3f %9.4f  %s"
              % (name, r["params"], r["acc"], r["acc_all"], r["ms_per_step"],
                 r["union_frac"] or 0, r["pair_rate"] or 0,
                 " ".join("%.3f" % c[k] for k in (50, 100, 200, 400) if k in c)),
              flush=True)
    return {"task": task.name, "H": 256, "B": 64, "steps": 400, "lr": 1e-3,
            "seed": 0, "threads": THREADS, "chance": round(1.0 / task.n_classes, 4),
            "total_train_steps": 400 * len(names),
            "note": "ms_per_step 只计训练循环（不含 eval）", "rows": rows}


def main():
    argv = sys.argv[1:]
    do_bench = "--smoke-only" not in argv
    do_smoke = "--bench-only" not in argv
    os.makedirs("results", exist_ok=True)
    payload = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "threads": THREADS,
               "torch": torch.__version__}
    if do_bench:
        payload["microbench"] = run_bench()
    if do_smoke:
        payload["smoke"] = run_smoke()

    # 合并写入（不覆盖上一次的另一半）
    if os.path.exists(OUT):
        try:
            old = json.load(open(OUT, encoding="utf-8"))
            for k, v in old.items():
                payload.setdefault(k, v)
        except Exception:
            pass
    json.dump(payload, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nwrote %s" % OUT)
    print("BENCH3_OK")


if __name__ == "__main__":
    main()
