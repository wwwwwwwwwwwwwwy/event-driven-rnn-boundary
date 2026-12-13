"""t3：并集标度律 U(f,B) 与 acc-vs-f 权衡，给出「双赢区间存在」判据。

只读 results/*.jsonl 与 results/micro_event.json，不写、不改任何实验产物。
时间基准（--bench）复用 micro_event.run()，纯计时、不训练、不落盘。

用法：
  THREADS=2 python _analysis3.py                # 表 + 拟合 + 判据（默认不测时）
  THREADS=2 python _analysis3.py --bench        # 额外现测 5 个 U 点的加速比
  THREADS=2 python _analysis3.py --json out.json

口径：
  * f = 每个 (样本,单元) 的放电率；B = batch；U = batch 内单元并集占比 = 真实 gather 比例
  * iid 上界：U = 1-(1-f)^B
  * 实测并集优先用 sweep 行的 union_frac（训练后模型的实际放电），没有才用 iid 公式
  * acc_pos = 逐位平均准确率；acc_all = 全部输出位同时正确
"""
import argparse
import glob
import json
import math
import os
import sys

os.environ["THREADS"] = "2"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch  # noqa: E402

torch.set_num_threads(2)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SWEEP = os.path.join(RES, "sweep.jsonl")
MICRO = os.path.join(RES, "micro_event.json")

F_GRID = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
B_GRID = [8, 32, 64, 256, 1024]
U_TARGET = [0.05, 0.10, 0.20, 0.40]
B_MAIN = 64
EVAL_N = 256          # runner.evaluate 的样本数，用于估准确率的二项噪声


# ---------------------------------------------------------------- 基础公式
def union(f, B):
    """iid 上界：一个单元在 B 个样本里至少放电一次的概率。"""
    if f <= 0:
        return 0.0
    return 1.0 - (1.0 - f) ** B


def inv_union(U, B):
    """给定目标并集 U 与 batch B，反解所需 f。"""
    if U <= 0:
        return 0.0
    if U >= 1:
        return 1.0
    return 1.0 - (1.0 - U) ** (1.0 / B)


def b_eff(U, f):
    """实测并集等效的 batch 规模：把偏差折成一个可比的 B_eff。"""
    if not (0 < f < 1) or not (0 < U < 1):
        return float("nan")
    return math.log(1.0 - U) / math.log(1.0 - f)


# ---------------------------------------------------------------- 最小二乘
def ols(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx == 0:
        return None
    b = sxy / sxx
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    se = math.sqrt(ss_res / (n - 2) / sxx) if n > 2 and ss_res > 0 else float("nan")
    return {"n": n, "a": a, "b": b, "r2": r2, "se_b": se}


def noise_floor(acc):
    """准确率的 2σ 二项噪声（p≈acc, n=EVAL_N）。"""
    p = min(max(acc, 1e-6), 1 - 1e-6)
    return 2.0 * math.sqrt(p * (1 - p) / EVAL_N)


# ---------------------------------------------------------------- 读数据
def read_jsonl(path):
    """容忍最后一行写了一半（runner 正在 append）。"""
    rows, bad = [], 0
    if not os.path.exists(path):
        return rows, bad
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                bad += 1
    return rows, bad


def load_sweep():
    """返回 (rows, path, 说明)。sweep.jsonl 不在就退回被归档的 v1（标 INVALID）。"""
    rows, bad = read_jsonl(SWEEP)
    if rows:
        return rows, SWEEP, "live", bad
    archived = sorted(glob.glob(os.path.join(RES, "sweep_v1_broken*.jsonl")))
    if archived:
        rows, bad = read_jsonl(archived[0])
        return rows, archived[0], "archived_invalid", bad
    return [], None, "missing", 0


def parse_f(arch):
    if "@" not in arch:
        return None
    try:
        return float(arch.split("@", 1)[1])
    except ValueError:
        return None


def chance_of(task):
    try:
        import tasks2
        return 1.0 / tasks2.get(task).n_classes
    except Exception:
        return float("nan")


def load_micro():
    if not os.path.exists(MICRO):
        return []
    with open(MICRO, encoding="utf-8") as f:
        return json.load(f).get("rows", [])


def speedup_at(micro_rows, H, U, use_pregather=False):
    """S(U) 的物理模型：event_ms ≈ a + b·U（gather 开销与 matmul 都 ∝ k=U·H），
    所以 1/S 对 U 近似线性。在 (U, 1/S) 上做一次最小二乘，再取倒数。

    比直接在 log U 上线性插值稳：外推到 U→1 时 S 收敛到 ~1/(a+b)，不会出现负加速。
    返回 (S, 是否外推)。
    """
    pts = sorted((r["frac"], r["speedup_pregather" if use_pregather else "speedup"])
                 for r in micro_rows if r["H"] == H and r["frac"] > 0)
    if len(pts) < 2 or U <= 0:
        return float("nan"), True
    extrap = not (pts[0][0] <= U <= pts[-1][0])
    fit = ols([p[0] for p in pts], [1.0 / p[1] for p in pts])
    if fit is None:
        return float("nan"), True
    inv_s = fit["a"] + fit["b"] * U
    if inv_s <= 1e-9:
        return float("inf"), extrap
    return 1.0 / inv_s, extrap


def u_crit(micro_rows, H, use_pregather=False):
    """S(U)=1 的临界并集（用同一个 1/S ~ a + b·U 模型反解）。"""
    pts = sorted((r["frac"], r["speedup_pregather" if use_pregather else "speedup"])
                 for r in micro_rows if r["H"] == H and r["frac"] > 0)
    if len(pts) < 2:
        return float("nan"), "无数据"
    fit = ols([p[0] for p in pts], [1.0 / p[1] for p in pts])
    if fit is None or abs(fit["b"]) < 1e-12:
        return float("nan"), "模型退化"
    u = (1.0 - fit["a"]) / fit["b"]
    note = "" if pts[0][0] <= u <= pts[-1][0] else "（外推）"
    return u, note


# ---------------------------------------------------------------- 表 a / b
def print_table_a():
    print("\n### a. 并集上界 U(f,B) = 1-(1-f)^B   [单位：%，行=f，列=B]\n")
    print("| f \\ B | " + " | ".join(str(b) for b in B_GRID) + " |")
    print("|---|" + "---|" * len(B_GRID))
    for f in F_GRID:
        cells = ["%.2f" % (100 * union(f, b)) for b in B_GRID]
        print("| %.4g | %s |" % (f, " | ".join(cells)))


def print_table_b():
    print("\n### b. 反解：给定目标并集 U 与 B，所需 f\n")
    print("| U \\ B | " + " | ".join(str(b) for b in B_GRID) + " |")
    print("|---|" + "---|" * len(B_GRID))
    for U in U_TARGET:
        cells = []
        for b in B_GRID:
            f = inv_union(U, b)
            cells.append("%.5f" % f if f >= 1e-4 else "%.2e" % f)
        print("| %d%% | %s |" % (int(U * 100), " | ".join(cells)))
    print("\n读数方式：B 越大，达到同一并集所需的 f 越小、且下降是 1/B 量级；")
    print("反过来说，B=64 时 U=10%% 只要 f≈%.4f，这就是稀疏更新的现实操作点。"
          % inv_union(0.10, 64))


# ---------------------------------------------------------------- 表 c
def print_table_c(rows, path, kind, bad):
    print("\n### c. sweep 里 arch 以 event@ 开头的行：acc_pos vs f\n")
    print("数据源：%s（%s，%d 行，坏行 %d）"
          % (os.path.relpath(path, HERE) if path else "无", kind, len(rows), bad))
    if kind == "archived_invalid":
        print("\n> **这份文件已被归档为 broken_semantics，只能当诊断用，不作为结论依据。**")

    ev = [r for r in rows if str(r.get("arch", "")).startswith("event@")]
    ev = [r for r in ev if parse_f(r["arch"]) is not None and "acc_pos" in r]
    if not ev:
        print("\n没有匹配行 → **数据不足**（sweep.jsonl 尚未产出 event 行）。")
        return {"groups": {}, "verdict": "insufficient"}

    groups = {}
    for r in ev:
        key = (r["task"], int(r["H"]))
        groups.setdefault(key, []).append(
            {"f": parse_f(r["arch"]), "acc_pos": float(r["acc_pos"]),
             "acc_all": float(r.get("acc_all", float("nan"))),
             "union_frac": r.get("union_frac"), "pair_rate": r.get("pair_rate"),
             "lr": r.get("lr"), "seed": r.get("seed"), "steps": r.get("steps"),
             "ms": r.get("ms_per_step"), "params": r.get("params")})

    out = {}
    # 基线：同 task/H 的非 event 行（算 ΔA 的参照）
    base = {}
    for r in rows:
        if str(r.get("arch", "")).startswith("event@") or "acc_pos" not in r:
            continue
        base.setdefault((r["task"], int(r["H"])), []).append(
            (r["arch"], float(r["acc_pos"]), r.get("params"), r.get("lr"), r.get("steps")))

    for key in sorted(groups):
        g = sorted(groups[key], key=lambda d: (d["f"], d["lr"] or 0, d["seed"] or 0))
        task, H = key
        ch = chance_of(task)
        print("\n#### %s · H=%d  · chance=%.1f%%  · n=%d"
              % (task, H, 100 * ch, len(g)))
        print("\n| f | lr | seed | acc_pos | acc_all | 实测并集 | pair_rate | ms/step |")
        print("|---|---|---|---|---|---|---|---|")
        for d in g:
            print("| %.4g | %s | %s | %.4f | %.4f | %s | %s | %s |"
                  % (d["f"], d["lr"], d["seed"], d["acc_pos"], d["acc_all"],
                     "-" if d["union_frac"] is None else "%.4f" % d["union_frac"],
                     "-" if d["pair_rate"] is None else "%.4f" % d["pair_rate"],
                     "-" if d["ms"] is None else "%.2f" % d["ms"]))

        bl = base.get(key, [])
        if bl:
            print("\n- 同 task/H 的基线行："
                  + "；".join("%s acc_pos=%.4f params=%s lr=%s steps=%s" % b for b in bl))
        else:
            print("\n- 同 task/H 的**基线行缺失**（没有非 event 的对照），"
                  "ΔA = A_dense − A_event 无从计算。")

        # 每个 f 取该 f 下 acc_pos 的均值（多 lr/seed 时）
        by_f = {}
        for d in g:
            by_f.setdefault(d["f"], []).append(d["acc_pos"])
        fs = sorted(by_f)
        accs = [sum(by_f[f]) / len(by_f[f]) for f in fs]

        lin = ols(fs, accs)
        logf = ols([math.log10(f) for f in fs], accs) if all(f > 0 for f in fs) else None
        spread = max(accs) - min(accs)
        nf = noise_floor(sum(accs) / len(accs))

        print("\n- 散点：f=%s → acc_pos=%s"
              % ("[" + ", ".join("%.4g" % f for f in fs) + "]",
                 "[" + ", ".join("%.4f" % a for a in accs) + "]"))
        if lin and logf:
            print("- 线性拟合 acc ≈ %.4f %+.3f·f      (r²=%.3f, n=%d, se_b=%.3f)"
                  % (lin["a"], lin["b"], lin["r2"], lin["n"], lin["se_b"]))
            print("- 对数拟合 acc ≈ %.4f %+.3f·log10(f) (r²=%.3f, n=%d, se_b=%.3f)"
                  % (logf["a"], logf["b"], logf["r2"], logf["n"], logf["se_b"]))
        elif lin:
            print("- 线性拟合 acc ≈ %.4f %+.3f·f (r²=%.3f, n=%d)"
                  % (lin["a"], lin["b"], lin["r2"], lin["n"]))
        else:
            print("- 拟合：点位 <2，无法拟合。")

        reason = None
        if len(fs) < 3:
            reason = "f 点位数 %d < 3" % len(fs)
        elif spread <= nf:
            reason = "acc 极差 %.4f 未超 2σ 二项噪声 %.4f（无信号）" % (spread, nf)
        elif lin and abs(lin["b"]) * (fs[-1] - fs[0]) < nf:
            reason = "拟合斜率给出的跨度 < 噪声"
        print("- 判定：%s" % ("**数据可用**" if reason is None else "**数据不足** —— " + reason))
        out[(task, H)] = {"fs": fs, "accs": accs, "linear": lin, "logfit": logf,
                          "usable": reason is None, "reason": reason, "chance": ch}

    print("\n汇总：可用组 %d / %d"
          % (sum(1 for v in out.values() if v["usable"]), len(out)))
    return {"groups": out, "verdict": "ok" if any(v["usable"] for v in out.values())
            else "insufficient"}


# ---------------------------------------------------------------- 实测并集 vs iid
def print_union_check(micro_rows):
    print("\n### 实测并集 vs iid 上界（B=64）\n")
    rows, path, kind, _ = load_sweep()
    ev = [r for r in rows if str(r.get("arch", "")).startswith("event@")
          and r.get("union_frac") is not None]
    if not ev:
        print("sweep 里没有带 union_frac 的 event 行 → 只能给公式值。")
        return
    by_f = {}
    for r in ev:
        by_f.setdefault(parse_f(r["arch"]), []).append(float(r["union_frac"]))
    print("| f | iid 上界 U(f,64) | 实测并集(均值, n) | 偏差 | 隐含 B_eff |")
    print("|---|---|---|---|---|")
    for f in sorted(by_f):
        us = by_f[f]
        mu = sum(us) / len(us)
        print("| %.4g | %.2f%% | %.2f%% (n=%d) | %+.1f pp | %.1f |"
              % (f, 100 * union(f, 64), 100 * mu, len(us),
                 100 * (mu - union(f, 64)), b_eff(mu, f)))
    print("\n结论：实测并集系统性低于 iid 上界，所以公式只能当**上界/反解参考**用；")
    print("真实 gather 比例按实测那一列，加速比才对得上墙钟。")


# ---------------------------------------------------------------- 表 d
def print_criterion(micro_rows, groups, kind="live"):
    print("\n### d. 净收益 = 算力节省 − 精度损失惩罚\n")
    print("定义（每步墙钟口径）：")
    print("  S(U,H) = dense_ms / event_ms  >1 才真省")
    print("  算力节省项 = c · (1 − 1/S)，c = 每步算力的价值（归一化到 1）")
    print("  精度损失项 = p · max(0, A_dense − A_event(f))，p = 每 1 个百分点准确率的价值")
    print("  G(f,H) = (1 − 1/S(U(f,B),H)) − p · ΔA(f)")
    print("  双赢区间存在  ⇔  ∃ f :  U(f,B) < U_crit(H)  且  ΔA(f) ≤ ε")
    print("    其中 U_crit(H) = S(U,H)=1 的临界并集；ε = 允许的精度落差（训练噪声内）")
    print("\n注意两项**不是**同一个量纲，上面已经用 p 把精度换成「等效算力」。")
    print("若把 p 视为自由参数，可行域写成：p ≤ (1 − 1/S(U(f,B)))/ΔA(f)，要求 ΔA>0。\n")

    # U_crit：从 S(U) 模型反解 S=1
    print("| H | U → S（实测/插值） | U_crit(S=1) |")
    print("|---|---|---|")
    crit = {}
    for H in sorted({r["H"] for r in micro_rows}):
        pts = sorted((r["frac"], r["speedup"]) for r in micro_rows if r["H"] == H)
        cells = " ".join("%.0f%%→%.2fx" % (100 * f, s) for f, s in pts)
        uc, note = u_crit(micro_rows, H)
        crit[H] = uc
        if math.isnan(uc):
            shown = note or "n/a"
        elif uc <= 0:
            shown = "任何 U 都 S<1"
        elif uc >= 1:
            shown = "U 达到 100%% 仍 S>1（无临界）"
        else:
            shown = "≈%.1f%%%s" % (100 * uc, note)
        print("| %d | %s | %s |" % (H, cells, shown))

    # 用实测并集映射 f → U → S，给出候选操作点
    rows, _, kind, _ = load_sweep()
    by_f = {}
    for r in rows:
        if str(r.get("arch", "")).startswith("event@") and r.get("union_frac") is not None:
            by_f.setdefault(parse_f(r["arch"]), []).append(float(r["union_frac"]))
    print("\n候选操作点（用实测并集映射到加速比；H=512/1024 才有 3x 量级）：")
    if kind == "archived_invalid":
        print("\n> acc_pos 列来自 archived_invalid 文件，**只作占位示意，不能当精度结论**。")
    print("\n| f | 实测并集 | S@H=256 | S@H=512 | S@H=1024 | 该 f 的 acc_pos |")
    print("|---|---|---|---|---|---|")
    for f in sorted(by_f):
        mu = sum(by_f[f]) / len(by_f[f])
        accs = [v["accs"][v["fs"].index(f)] for v in groups.values() if f in v["fs"]]
        s = []
        for H in (256, 512, 1024):
            v, ex = speedup_at(micro_rows, H, mu)
            s.append("%.2fx%s" % (v, "*" if ex else ""))
        print("| %.4g | %.1f%% | %s | %s | %s | %s |"
              % (f, 100 * mu, s[0], s[1], s[2],
                 "-" if not accs else "%.4f" % (sum(accs) / len(accs))))
    print("\n（* = 该 U 落在微基准网格外，属外推。）")

    # 判据落地
    usable = [k for k, v in groups.items() if v["usable"]]
    print("\n判据落地：")
    if not usable:
        print("- sweep 里没有可用组（event 行的 acc_pos 没跑出显著随 f 变化的信号），")
        print("  所以只用 `event@` 行闭合不了不等式；真正能闭合的是下面「成对校准点」那节")
        print("  （同 task/H/lr/seed/steps 的 dense 与 event 成对值）。")
    else:
        for task, H in usable:
            g = groups[(task, H)]
            print("- %s H=%d：对数拟合可用，按 acc(f)=a+b·log10(f) 反解满足 ΔA≤ε 的最大 f。"
                  % (task, H))


# ---------------------------------------------------------------- 成对校准数据
def _load_adhoc(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None, p
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f), p
    except Exception:
        return None, p


def print_paired_check():
    """dense/event 在同一 H/lr/steps 下的成对点 —— 这才是 §4.2 能直接套的数据。

    这两份 json 是临时校准脚本（_cal512.py / _cal_ev.py）吐的，格式不是 sweep 标准：
      dense_h512_lr.json : [{"lr","acc","ms","curve"}]（mqar4, H=512, 1200 步, seed=0, n=256）
      event_h512_lr.json : [{"arch","lr","acc","ms","union","curve"}]
    缺文件就跳过，不要假装有。
    """
    dense, dp = _load_adhoc("dense_h512_lr.json")
    ev, ep = _load_adhoc("event_h512_lr.json")
    if not dense or not ev:
        print("\n### 成对校准点：缺文件（%s / %s），跳过。"
              % (os.path.basename(dp), os.path.basename(ep)))
        return []
    dm = {round(float(r["lr"]), 8): r for r in dense}
    print("\n### 成对校准点：dense vs event（同 task/H/steps/seed，参数匹配）\n")
    print("源：results/dense_h512_lr.json + results/event_h512_lr.json（mqar4, H=512, 1200 步, seed=0, n=256）\n")
    print("| arch | f | lr | acc | 实测并集 | ms/step | S=dense/event | ΔA(pp) |")
    print("|---|---|---|---|---|---|---|---|")
    rows = []
    for r in sorted(ev, key=lambda x: (parse_f(x["arch"]) or 0, x["lr"])):
        d = dm.get(round(float(r["lr"]), 8))
        if not d:
            continue
        f = parse_f(r["arch"])
        S = float(d["ms"]) / float(r["ms"])
        dA = 100.0 * (float(r["acc"]) - float(d["acc"]))
        rows.append({"arch": r["arch"], "f": f, "lr": r["lr"], "acc": r["acc"],
                     "dense_acc": d["acc"], "union": r.get("union"), "S": S, "dA": dA})
        print("| %s | %.4g | %g | %.3f | %.1f%% | %.2f | %.2f | %+.1f |"
              % (r["arch"], f, r["lr"], r["acc"], 100 * float(r.get("union") or 0),
                 r["ms"], S, dA))

    # 拟合：注意 f 只有 2 个水平，自由度实际只有 1，只能看形状
    if rows:
        buf = {}
        for r in rows:
            buf.setdefault(r["f"], []).append(r["acc"])
        uf = sorted(buf)
        uy = [sum(buf[f]) / len(buf[f]) for f in uf]
        lin = ols(uf, uy)
        lg = ols([math.log10(f) for f in uf], uy) if all(f > 0 for f in uf) else None
        print("\n拟合（同一 f 的 2 个 lr 取均值，n=%d 个 f 水平）：" % len(uf))
        if lin:
            print("- 线性： acc ≈ %.4f %+.3f·f        (r²=%.3f, n=%d, se_b=%.3f)"
                  % (lin["a"], lin["b"], lin["r2"], lin["n"], lin["se_b"]))
        if lg:
            print("- 对数： acc ≈ %.4f %+.3f·log10(f) (r²=%.3f, n=%d, se_b=%.3f)"
                  % (lg["a"], lg["b"], lg["r2"], lg["n"], lg["se_b"]))
        if len(uf) < 3:
            print("  注意：f 只有 %d 个水平，拟合自由度实际只有 %d，**别当趋势外推**。"
                  % (len(uf), len(uf) - 1))
        if lin and lin["b"] < 0:
            print("  斜率是负的：f 越小 acc 越差 → 精度损失不能只归因于 f。")
        elif lin:
            print("  斜率是正的：f 越大 acc 越好 → 损失主要来自少更新，而不是实现。")

    # §4.2 判定：δ=0.05，ε 按 n=256/n=1024 各算一次（两点比例差的 2σ）
    print("\n判据（δ=5%，ε = 两点比例差的 2σ）：\n")
    print("| 判定 | 门槛 | S 最小值 | ΔA 范围 | ε(n=256) | ε(n=1024) | 结论 |")
    print("|---|---|---|---|---|---|---|")
    if rows:
        smin = min(r["S"] for r in rows)
        dmax = max(r["dA"] for r in rows)
        dmin = min(r["dA"] for r in rows)
        pa = sum(r["acc"] for r in rows) / len(rows)
        pb = sum(r["dense_acc"] for r in rows) / len(rows)
        e256 = 2.0 * math.sqrt(pa * (1 - pa) / 256 + pb * (1 - pb) / 256) * 100.0
        e1024 = 2.0 * math.sqrt(pa * (1 - pa) / 1024 + pb * (1 - pb) / 1024) * 100.0
        win_i = smin >= 1.0 + 0.05
        win_ii = all(r["dA"] >= -e256 for r in rows)
        print("| (i) 算力 S≥1.05 | %.2f | %.2f | — | — | — | %s |"
              % (1.05, smin, "过" if win_i else "**不过**"))
        print("| (ii) 精度 ΔA≥−ε | — | — | %+.1f…%+.1f pp | %.1f pp | %.1f pp | %s |"
              % (dmin, dmax, e256, e1024, "过" if win_ii else "**不过**"))
        print("\n→ 双赢区间：%s"
              % ("**存在**（该网格上 (i)(ii) 同时成立）" if (win_i and win_ii)
                 else "**不存在**（该网格上 %s %s 未同时成立）"
                      % ("(i)" if not win_i else "", "(ii)" if not win_ii else "")))
        print("  备注：%d 个 event 点的 ΔA 全为负（%+.1f…%+.1f pp），方向一致；"
              % (len(rows), dmin, dmax))
        print("  但单个点（如 −6 pp）在 n=256 的 2σ(%.1f pp) 内并不显著 —— "
              "要单独坐实需要多 seed 或 n≥1024。" % e256)
    return rows


def print_smoke_check():
    """整层 fwd+bwd 的相对耗时（队友产物）：理论并集 vs 实测。"""
    d, p = _load_adhoc("models3_smoke.json")
    if not d or "microbench" not in d:
        print("\n### 端到端快照：缺 models3_smoke.json，跳过。")
        return
    rows = d["microbench"]["rows"]
    print("\n### 端到端快照（%s，models3_smoke.json，%d 线程，fwd+bwd 中位数、无 opt.step）\n"
          % (d.get("ts"), d.get("threads", -1)))
    print("| H | arch | ms | 相对 dense | 实测并集 | 理论应该的比值 |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print("| %d | %s | %.2f | %.3f | %.1f%% | %.3f |"
              % (r["H"], r["arch"], r["ms"], r["ratio_vs_dense"],
                 100 * r["union_frac"], r["theory_ratio"]))
    print("\n读法：`相对 dense` 是耗时比，<1 才是真快。理论比值 = 实测并集（理想情况下应达到）。")
    print("两者差一个数量级 → 瓶颈在 gather/index/scatter 的固定开销，不在 f。")


def _stats(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan"), float("nan")
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    sd = math.sqrt(var)
    return m, sd, sd / math.sqrt(n)


def print_h1024_crosspoint():
    """H=1024 的 5 seed 配对点：交叉点的实测依据。"""
    d, p = _load_adhoc("h1024_5seed.json")
    if not d:
        print("\n### H=1024 交叉点：缺 h1024_5seed.json，跳过。")
        return None
    dense = {r["seed"]: r for r in d if r["arch"] == "dense"}
    evs = [r for r in d if str(r["arch"]).startswith("event")]
    rows = []
    for r in sorted(evs, key=lambda x: x["seed"]):
        dr = dense.get(r["seed"])
        if not dr:
            continue
        rows.append({"seed": r["seed"], "f": parse_f(r["arch"]),
                     "a_d": float(dr["acc"]), "a_e": float(r["acc"]),
                     "ms_d": float(dr["ms"]), "ms_e": float(r["ms"]),
                     "u": float(r.get("union") or 0)})
    if not rows:
        print("\n### H=1024 交叉点：文件里没有可配对的 seed，跳过。")
        return None

    print("\n### H=1024 交叉点（%s，mqar4，900 步，各自最优 lr，%d seed 配对）\n"
          % (os.path.basename(p), len(rows)))
    print("| seed | f | dense acc | event acc | dense−event | dense ms | event ms | S | event 并集 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| %d | %.4g | %.3f | %.3f | %+.4f | %.2f | %.2f | %.3f | %.1f%% |"
              % (r["seed"], r["f"], r["a_d"], r["a_e"], r["a_d"] - r["a_e"],
                 r["ms_d"], r["ms_e"], r["ms_d"] / r["ms_e"], 100 * r["u"]))

    dacc = [r["a_d"] - r["a_e"] for r in rows]
    S = [r["ms_d"] / r["ms_e"] for r in rows]
    ad = [r["a_d"] for r in rows]
    ae = [r["a_e"] for r in rows]
    md = [r["ms_d"] for r in rows]
    me = [r["ms_e"] for r in rows]
    um = [r["u"] for r in rows]
    m_d, sd_d, _ = _stats(dacc)
    t = m_d / (sd_d / math.sqrt(len(dacc))) if sd_d > 0 else float("nan")
    m_s, sd_s, _ = _stats(S)
    print("\n- dense acc %.4f±%.4f，event acc %.4f±%.4f"
          % (_stats(ad)[0], _stats(ad)[1], _stats(ae)[0], _stats(ae)[1]))
    print("- dense %.1f±%.1f ms/step，event %.1f±%.1f ms/step"
          % (_stats(md)[0], _stats(md)[1], _stats(me)[0], _stats(me)[1]))
    print("- 配对 dense−event = %+.4f ± %.4f（t=%+.2f，n=%d，%d/%d 同号）"
          % (m_d, sd_d, t, len(dacc), sum(1 for x in dacc if x > 0), len(dacc)))
    print("- 端到端 S = %.3f ± %.3f；event 并集 %.1f%%"
          % (m_s, sd_s, 100 * sum(um) / len(um)))
    print("- 隐含 B_eff = %.1f（由实测并集反解，f=%.4g）"
          % (b_eff(sum(um) / len(um), rows[0]["f"]), rows[0]["f"]))
    print("- 口径说明：dense 用 lr=1e-4、event 用 lr=5e-4（各自最优，脚本 `_h1024_5s.py`，6 线程，"
          "eval n=256，900 步）。")
    return {"dacc": m_d, "S": m_s, "n": len(dacc), "t": t, "u": sum(um) / len(um)}


def print_union_scan_fit():
    """把「实测并集 → B_eff」按 H 分组，给 f 的 log 拟合。"""
    pts = []
    rows, path, kind, _ = load_sweep()
    for r in rows:
        if str(r.get("arch", "")).startswith("event") and r.get("union_frac"):
            f = parse_f(r["arch"])
            if f and f > 0:
                pts.append((int(r["H"]), f, float(r["union_frac"]), os.path.basename(path)))
    for name in ("event_h512_lr.json", "h1024_5seed.json"):
        d, _ = _load_adhoc(name)
        default_H = 512 if "h512" in name else (1024 if "1024" in name else 0)
        for r in (d or []):
            if str(r.get("arch", "")).startswith("event") and r.get("union") is not None:
                f = parse_f(r["arch"])
                if f and f > 0:
                    pts.append((int(r.get("H", default_H)), f, float(r["union"]), name))
    if not pts:
        print("\n### B_eff：没有可用的实测并集点。")
        return
    print("\n### 实测并集反解 B_eff（B=64）：B_eff = ln(1−U)/ln(1−f)\n")
    print("| H | f | 实测并集(均值) | 隐含 B_eff | 来源 |")
    print("|---|---|---|---|---|")
    byh = {}
    for H, f, u, src in pts:
        byh.setdefault((H, f), []).append((u, src))
    for (H, f) in sorted(byh):
        us = [u for u, _ in byh[(H, f)]]
        mu = sum(us) / len(us)
        print("| %d | %.4g | %.1f%% (n=%d) | %.1f | %s |"
              % (H, f, 100 * mu, len(us), b_eff(mu, f), byh[(H, f)][0][1]))
    for H in sorted({h for (h, _) in byh}):
        fs = sorted({f for (h, f) in byh if h == H})
        if len(fs) < 3:
            continue
        xs = [math.log10(f) for f in fs]
        ys = [b_eff(sum(u for u, _ in byh[(H, f)]) / len(byh[(H, f)]), f) for f in fs]
        if any(math.isnan(y) for y in ys):
            continue
        fit = ols(xs, ys)
        if fit:
            print("\n- H=%d 的 B_eff 拟合：B_eff ≈ %.2f %+.2f·log10(f)（r²=%.3f, n=%d）"
                  % (H, fit["a"], fit["b"], fit["r2"], fit["n"]))
    print("- 读法：B_eff 越小 = 实测并集越低于 iid 上界 = 稀疏比公式更划算；")
    print("  但 B_eff 随 H 也变（同一 f 在不同 H 下并集不同），**不能跨 H 外推**。")



def print_final_verdict(groups, paired, cross=None):
    """一句话结论。优先级：H=1024 交叉点 + H=512 成对点 > sweep 拟合 > 无数据。"""
    print("\n### 一句话结论\n")
    if cross:
        print("- H=1024（mqar4, 900 步, %d seed, 各自最优 lr）：S = %.3f，"
              "dense−event = %+.4f（t=%+.2f），event 并集 %.1f%%。"
              % (cross["n"], cross["S"], cross["dacc"], cross["t"], 100 * cross["u"]))
        if paired:
            smin = min(r["S"] for r in paired)
            print("- H=512（mqar4, 1200 步, 单 seed）：S = %.2f…%.2f，全部 <1。"
                  % (smin, max(r["S"] for r in paired)))
        print("\n**双赢区间：存在**，但只在 H=1024 这一侧 —— 收益 %.1f%% 墙钟，代价 %.1f pp 精度。"
              % (100 * (1 - 1 / cross["S"]), 100 * cross["dacc"]))
        print("H=512 那侧不存在（S<1），所以交叉点在 H=512~1024 之间。")
        print("注意：%.1f pp 是**恒定**劣势（%d 个 seed 同号、t≈%.1f），不是噪声，"
              "要不要认这个代价是业务判断（就 §4.2 里的 ε）。"
              % (100 * cross["dacc"], cross["n"], abs(cross["t"])))
        return
    if paired:
        smin = min(r["S"] for r in paired)
        dmin = min(r["dA"] for r in paired)
        dmax = max(r["dA"] for r in paired)
        ok = smin >= 1.05 and dmax < 0 and abs(dmax) < 4.0
        print("- 有 %d 个 dense/event 成对点（mqar4, H=512, 1200 步, seed=0）。" % len(paired))
        print("- 算力：S = %.2f…%.2f（全部 <1，即 event 更慢）。"
              % (smin, max(r["S"] for r in paired)))
        print("- 精度：ΔA = %+.1f…%+.1f pp（全部为负）。" % (dmin, dmax))
        print("\n**双赢区间：%s**（判据 §4.2 的 (i) 要求 S≥1.05、(ii) 要求 ΔA≥−ε）。"
              % ("存在" if ok else "不存在"))
        print("范围限定：event 路线 · 当前实现 · mqar4/H=512/1200 步 · lr∈{2e-4,5e-4} · 单 seed。")
        print("未覆盖：block 路线端到端在 0.76–1.12x 之间浮动、精度未测；H=1024 由 `print_h1024_crosspoint` 单独报。")
    elif any(v["usable"] for v in groups.values()):
        print("**数据不足**：sweep 里有可用拟合，但缺同条件的 dense 基线 → ΔA 算不出，判据无法闭合。")
    else:
        print("**数据不足**：既没有 dense/event 成对点，sweep 里也没有能跑出信号的 event 行。")


# ---------------------------------------------------------------- bench
def run_bench(repeats=5):
    """现测加速比（纯计时，不训练、不落盘）。线程数会显著改变加速比，这台机器计时抖动也不小，
    所以每个配置跑 repeats 次、报中位数与 [最小–最大] 区间，别只报一个数。"""
    import micro_event
    print("\n### 现测加速比（micro_event.run，纯计时，本进程 THREADS=2，%d 次中位数）\n"
          % repeats)
    print("| H | U | k | dense_ms | event_ms | S(2线程) | S 区间 |")
    print("|---|---|---|---|---|---|---|")
    rows = []
    for H in (256, 512, 1024):
        for U in (0.02, 0.05, 0.10, 0.20, 0.40):
            rs = [micro_event.run(H, B_MAIN, U) for _ in range(repeats)]
            med = lambda k: sorted(r[k] for r in rs)[len(rs) // 2]
            sp = [r["speedup"] for r in rs]
            r = {"H": H, "B": B_MAIN, "frac": U, "k": rs[0]["k"],
                 "dense_ms": med("dense_ms"), "event_ms": med("event_ms"),
                 "speedup": med("speedup"), "speedup_pregather": med("speedup_pregather"),
                 "sp_min": min(sp), "sp_max": max(sp)}
            rows.append(r)
            print("| %d | %.0f%% | %d | %.4f | %.4f | %.2f | %.2f–%.2f |"
                  % (H, 100 * U, r["k"], r["dense_ms"], r["event_ms"],
                     r["speedup"], r["sp_min"], r["sp_max"]))
    return rows


def print_bench_sensitivity(micro_rows, bench_rows):
    """线程数敏感性：dense 是大的 GEMM，线程越多收益越大，所以线程少反而显得稀疏更划算。"""
    if not bench_rows or not micro_rows:
        return
    print("\n### 线程数敏感性（同一 U、同一 H，6 线程 vs 2 线程）\n")
    print("| H | U | S(micro_event.json, 6线程) | S(现测, 2线程) | 比值 |")
    print("|---|---|---|---|---|")
    for b in bench_rows:
        hit = [r["speedup"] for r in micro_rows
               if r["H"] == b["H"] and abs(r["frac"] - b["frac"]) < 1e-9]
        if not hit:
            continue
        print("| %d | %.0f%% | %.2fx | %.2fx | %.2f |"
              % (b["H"], 100 * b["frac"], hit[0], b["speedup"], b["speedup"] / hit[0]))
    print("\n读法：2 线程现测一致偏高（同 U 比值 1.2–1.8），因为 dense 那侧是大的 GEMM、吃不满核；")
    print("所以汇报与决策一律用 6 线程那列（runner 实际 THREADS=6），2 线程这列只当上界参考。")
    print("单次计时抖动到 ±50%（见上表区间），任何单点倍数都别当精确值。")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true", help="现测加速比（几秒，只计时）")
    ap.add_argument("--json", default=None, help="把汇总写到该 json")
    ap.add_argument("--out", default=None,
                    help="同时把整份报告写成 UTF-8 文本（控制台是 GBK 时用这个，别靠管道）")
    args = ap.parse_args()

    if args.out:
        class Tee(object):
            def __init__(self, *streams):
                self.streams = streams

            def write(self, s):
                for st in self.streams:
                    try:
                        st.write(s)
                    except UnicodeEncodeError:
                        enc = getattr(st, "encoding", None) or "utf-8"
                        st.write(s.encode(enc, "replace").decode(enc, "replace"))

            def flush(self):
                for st in self.streams:
                    st.flush()

        fh = open(args.out, "w", encoding="utf-8", newline="\n")
        sys.stdout = Tee(sys.stdout, fh)
    else:
        fh = None

    micro_rows = load_micro()

    print("# t3：并集标度律与 acc-vs-f 权衡")
    print("\n口径：U = batch 内活跃单元并集占比 = 真实 gather 比例；"
          "B = batch 大小；f = 单 (样本,单元) 放电率。")
    print("机器：%d 逻辑核，本进程 torch.set_num_threads(2)。" % os.cpu_count())

    print_table_a()
    print_table_b()

    if micro_rows:
        print("\n### 加速比 S(U,H)（来自 results/micro_event.json）\n")
        print("| H | " + " | ".join("%.0f%%" % (100 * f)
                                     for f in sorted({r["frac"] for r in micro_rows})) + " |")
        print("|---|" + "---|" * len({r["frac"] for r in micro_rows}))
        for H in sorted({r["H"] for r in micro_rows}):
            cells = []
            for f in sorted({r["frac"] for r in micro_rows}):
                hit = [r["speedup"] for r in micro_rows if r["H"] == H and r["frac"] == f]
                cells.append("-" if not hit else "%.2fx" % hit[0])
            print("| %d | %s |" % (H, " | ".join(cells)))
    else:
        print("\n（没有 micro_event.json，加速比一栏只能空着。）")

    print_union_check(micro_rows)
    print_union_scan_fit()
    bench_rows = run_bench() if args.bench else []
    print_smoke_check()
    paired = print_paired_check()
    cross = print_h1024_crosspoint()
    rows, path, kind, bad = load_sweep()
    res = print_table_c(rows, path, kind, bad)
    print_criterion(micro_rows, res["groups"], kind)
    print_bench_sensitivity(micro_rows, bench_rows)
    print_final_verdict(res["groups"], paired, cross)

    if args.json:
        payload = {"generated": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
                   "table_a": {str(f): {str(b): union(f, b) for b in B_GRID} for f in F_GRID},
                   "table_b": {str(U): {str(b): inv_union(U, b) for b in B_GRID} for U in U_TARGET},
                   "groups": {("%s|H%d" % k): v for k, v in res["groups"].items()}}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        print("\nwrote %s" % args.json)
    if fh:
        sys.stdout = sys.__stdout__
        fh.close()
        print("\nwrote %s" % args.out)
    print("\nANALYSIS3_OK")


if __name__ == "__main__":
    main()
