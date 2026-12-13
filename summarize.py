"""把 sweep.jsonl 汇总成可判定的表。

判定纪律（沿用上一轮）：
  1. 每臂取**自己的最优学习率**（按逐位准确率中位数选），不共用 lr。
  2. 报告失败率（acc 低于"机会线×1.5"的种子数），双峰均值无意义。
  3. 参数匹配：只和参数差 ≤25% 的臂比。
  4. 算力匹配：用实测 ms/step，不用名义 FLOPs。
  5. 事件驱动额外报告 union_frac（batch 并集 = 真实计算量）。

用法：python summarize.py [--write]
"""
import io
import json
import os
import sys
from collections import defaultdict

import numpy as np

SWEEP = "results/sweep.jsonl"
CHANCE = {"mqar4": 1 / 16, "mqar8": 1 / 16, "copy8": 1 / 16, "copy16": 1 / 16, "dmts": 0.5}


def load():
    if not os.path.exists(SWEEP):
        return []
    rows = []
    with io.open(SWEEP, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "error" in r:
                continue
            rows.append(r)
    return rows


def main():
    rows = load()
    if not rows:
        print("尚无数据")
        return
    print("共 %d 个完成的 run，覆盖 %d 个 (task,arch,H) 组"
          % (len(rows), len({(r["task"], r["arch"], r["H"]) for r in rows})))

    # 按 (task, arch, H) 聚合，再选最优 lr
    by = defaultdict(list)
    for r in rows:
        by[(r["task"], r["arch"], r["H"], r["lr"])].append(r)

    cells = {}
    for (task, arch, H, lr), rs in by.items():
        accs = np.array([x["acc_pos"] for x in rs])
        ch = CHANCE[task]
        key = (task, arch, H)
        rec = {"lr": lr, "n": len(rs), "acc_mean": float(accs.mean()),
               "acc_median": float(np.median(accs)), "acc_sd": float(accs.std(ddof=1)) if len(rs) > 1 else 0.0,
               "fails": int((accs < 1.5 * ch).sum()),
               "ms": float(np.mean([x["ms_per_step"] for x in rs])),
               "params": rs[0]["params"],
               "union": float(np.mean([x["union_frac"] for x in rs if x.get("union_frac") is not None] or [1.0]))}
        if key not in cells or rec["acc_median"] > cells[key]["acc_median"]:
            cells[key] = rec

    print("\n每组取该臂自己的最优 lr 后的结果：")
    hdr = "%-8s %-14s %4s %3s %8s %8s %7s %6s %9s %10s" % (
        "task", "arch", "H", "n", "acc_med", "acc_mean", "sd", "fail", "params", "ms/step")
    print(hdr)
    print("-" * len(hdr))
    for key in sorted(cells):
        task, arch, H = key
        c = cells[key]
        extra = ""
        if arch.startswith("event"):
            extra = " union=%.1f%%" % (100 * c["union"])
        print("%-8s %-14s %4d %3d %8.3f %8.3f %7.3f %6d %9d %10.2f%s"
              % (task, arch, H, c["n"], c["acc_median"], c["acc_mean"], c["acc_sd"],
                 c["fails"], c["params"], c["ms"], extra))

    # 参数匹配 + 算力匹配：每个任务里，事件驱动 vs 稠密
    print("\n=== 事件驱动 vs 稠密（同任务、同 H、参数相同）===")
    verdicts = []
    for task in sorted({k[0] for k in cells}):
        for H in sorted({k[2] for k in cells if k[0] == task}):
            base = cells.get((task, "dense", H))
            if not base:
                continue
            for arch in sorted({k[1] for k in cells if k[0] == task and k[2] == H}):
                if not arch.startswith("event"):
                    continue
                ev = cells[(task, arch, H)]
                if abs(ev["params"] - base["params"]) / base["params"] > 0.25:
                    continue
                d = ev["acc_median"] - base["acc_median"]
                speed = base["ms"] / ev["ms"]
                verdicts.append({"task": task, "H": H, "arch": arch,
                                 "d_acc": round(d, 4), "speedup": round(speed, 2),
                                 "union": round(ev["union"], 3),
                                 "params": ev["params"], "base_params": base["params"]})
                print("  %-8s H=%4d %-12s Δacc %+.3f  墙钟 %5.2f×  并集 %5.1f%%  参数 %d/%d"
                      % (task, H, arch, d, speed, 100 * ev["union"],
                         ev["params"], base["params"]))

    # 结论：存在"既不掉精度又快"的格吗
    print("\n=== 判定：有没有既保精度又真省时间的格 ===")
    good = [v for v in verdicts if v["d_acc"] >= -0.02 and v["speedup"] > 1.05]
    if good:
        print("  有 %d 格同时满足 Δacc ≥ -0.02 且墙钟 >1.05×：" % len(good))
        for v in good:
            print("    %s H=%d %s  Δacc %+.3f  墙钟 %.2f×  并集 %.1f%%"
                  % (v["task"], v["H"], v["arch"], v["d_acc"], v["speedup"], 100 * v["union"]))
    else:
        print("  没有。事件驱动在当前实现下未找到"保精度 + 真省时间"的区间。")

    out = {"cells": [{"task": k[0], "arch": k[1], "H": k[2], **v} for k, v in cells.items()],
           "verdicts": verdicts, "n_runs": len(rows)}
    io.open("results/summary.json", "w", encoding="utf-8").write(
        json.dumps(out, indent=1, ensure_ascii=False))
    print("\nwrote results/summary.json")


if __name__ == "__main__":
    main()
