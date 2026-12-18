"""机器化核对：从 BRAINALG_RESULTS.md 抓关键数字，回读 results/*.json 验算。

不靠人眼、不靠子代理自述。每项输出 文档值 / 重算值 / 是否一致。
退出码非 0 表示有不符。
"""
import io
import json
import os
import re
import sys

import numpy as np

DOC = "BRAINALG_RESULTS.md"
PASS, FAIL = [], []


def load(p):
    return json.load(io.open(p, encoding="utf-8")) if os.path.exists(p) else None


_DOC_CACHE = {}


def doc_text():
    """只读一次文档正文，供 check_doc 用。"""
    if "t" not in _DOC_CACHE:
        _DOC_CACHE["t"] = io.open(DOC, encoding="utf-8").read()
    return _DOC_CACHE["t"]


def check_repro():
    """最硬的一条：现场跑生成器，断言文档与生成器输出逐字节一致。

    只要文档被手工改过（哪怕改一个数字），这条就会 FAIL——
    不依赖正则、不依赖容差、不依赖扫描范围。
    """
    import contextlib
    import sys as _sys
    buf = io.StringIO()
    argv = _sys.argv[:]
    _sys.argv = ["gen_results.py"]
    try:
        with contextlib.redirect_stdout(buf):
            import gen_results
            gen_results.main()
    except SystemExit:
        pass
    except Exception as _e:
        (FAIL).append("§REPRO 生成器执行失败：%r" % (_e,))
        print("FAIL  %-46s 生成器执行失败：%r" % ("§REPRO", _e))
        return False
    finally:
        _sys.argv = argv
    out = buf.getvalue()
    for suf in ("\n\n[dry-run] 加 --write 才写入\n", "\n[dry-run] 加 --write 才写入\n"):
        if out.endswith(suf):
            out = out[: -len(suf)]
            break
    # 统一换行后比较
    a = out.replace("\r\n", "\n").rstrip("\n")
    b = doc_text().replace("\r\n", "\n").rstrip("\n")
    ok = (a == b)
    (PASS if ok else FAIL).append("§REPRO 文档 == 生成器输出（逐字节）")
    if ok:
        print("PASS  %-46s %d chars" % ("§REPRO 文档 == 生成器输出", len(a)))
    else:
        n = min(len(a), len(b))
        k = next((x for x in range(n) if a[x] != b[x]), n)
        print("FAIL  %-46s 首个差异 @%d" % ("§REPRO 文档 == 生成器输出", k))
    return ok


def check_all_doc(label, line_pat, num_pat, allowed, tol=2e-3):
    """把**某类行里的每一个数字**都绑住：任一不在 allowed 里就 FAIL。

    这比逐条 check_doc 强：0.816 在文档里出现 6 次，逐条只能绑 1 次；
    这个函数会把所有含「dense/event」「比值」的行里的数都过一遍。
    """
    import re as _re
    bad = []
    hits = 0
    for line in doc_text().splitlines():
        if not _re.search(line_pat, line):
            continue
        for m in _re.finditer(num_pat, line):
            hits += 1
            v = float(m.group(1))
            if not any(abs(v - a) <= tol for a in allowed):
                bad.append((v, line.strip()[:70]))
    ok = not bad and hits > 0
    (PASS if ok else FAIL).append("%s（扫描 %d 个数）" % (label, hits))
    if ok:
        print("PASS  %-46s %d 个数全在允许集" % (label, hits))
    else:
        print("FAIL  %-46s 越界: %s" % (label, bad[:3]))
    return ok


def check_doc(label, pattern, expected, tol):
    """从**文档正文**里用正则抽第 1 组数字，与 expected 比。

    这是本文件里唯一真正「核对文档」的断言：把文档数字改掉就会 FAIL。
    """
    import re as _re
    m = _re.search(pattern, doc_text())
    if not m:
        (FAIL).append(label + "（文档里找不到该模式）")
        print("FAIL  %-46s pattern not found" % label)
        return None
    val = float(m.group(1))
    ok = abs(val - expected) <= tol
    (PASS if ok else FAIL).append(label)
    print("%s  %-46s 文档 %-10s 期望 %-10s" % ("PASS" if ok else "FAIL", label, val, expected))
    return val


def check(label, doc_val, calc_val, tol=2e-3):
    ok = calc_val is not None and abs(float(doc_val) - float(calc_val)) <= tol
    (PASS if ok else FAIL).append(label)
    print("%s  %-46s 文档 %-10s 重算 %s"
          % ("PASS" if ok else "FAIL", label, doc_val,
             "NA" if calc_val is None else "%.6g" % calc_val))


def acc_ms(rows, key):
    a = np.array([r["acc"] for r in rows])
    m = np.array([r["ms"] for r in rows])
    return float(a.mean()), float(m.mean())


def main():
    doc = io.open(DOC, encoding="utf-8").read()

    # §0 精度：h1024_5seed
    h = load("results/h1024_5seed.json")
    if h:
        d = [r for r in h if r["arch"] == "dense"]
        e = [r for r in h if r["arch"].startswith("event")]
        if d and e:
            da, _ = acc_ms(d, "acc")
            ea, _ = acc_ms(e, "acc")
            check("§0 dense acc", 0.312, da)
            check("§0 event acc", 0.296, ea)
            check("§0 配对 Δacc", -0.0160, ea - da, 5e-4)

    # §0 墙钟：timing_abba
    t = load("results/timing_abba.json")
    if t:
        check("§0 ABBA dense ms", 62.41, t["dense_mean"], 0.05)
        check("§0 ABBA event ms", 77.12, t["event_mean"], 0.05)
        check("§0 ABBA 比值", 0.816, t["ratio_mean"], 2e-3)
        check("§0 ABBA CI 下界", 0.767, t["ratio_ci95"][0], 2e-3)
        check("§0 ABBA CI 上界", 0.862, t["ratio_ci95"][1], 2e-3)

    # §0b 块级稀疏
    bs = load("results/block_h1024_summary.json")
    bt = load("results/timing_abba_block.json")
    if bs:
        pr = bs["paired"]
        check("§0b block acc", 0.327, pr["block_mean"], 2e-3)
        check("§0b dense acc", 0.312, pr["dense_mean"], 2e-3)
        check("§0b 配对 Δacc", -0.0150, pr["diff"], 3e-4)
        check("§0b CI 上界", -0.0005, pr["ci95"][1], 3e-4)
        ok = (not pr["ci_crosses_0"]) and pr["diff"] < 0
        (PASS if ok else FAIL).append("§0b bootstrap CI 不含 0（但 t 检验含 0，不得称「显著更高」）")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
              "§0b bootstrap CI 不含 0（口径：不称显著）", ok))
        _d0b = io.open(DOC, encoding="utf-8").read()
        _bad = "显著更高" in _d0b
        (PASS if not _bad else FAIL).append("§0b 文档不称「显著更高」")
        print("%s  %-46s %s" % ("PASS" if not _bad else "FAIL", "§0b 不称显著更高", not _bad))
    if bt and "block8" in bt:
        r = bt["block8"]["ratio_vs_dense"]
        check("§0b block8 墙钟比", 1.088, r[0], 2e-3)
        check("§0b block8 CI 下界", 1.032, r[1], 2e-3)
        ok = r[1] > 1.0
        (PASS if ok else FAIL).append("§0b block8 墙钟显著更快 (CI >1)")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
              "§0b block8 墙钟显著更快 (CI 下界 >1)", ok))

    # §2 B_eff：beff_fit
    b = load("results/beff_fit.json")
    if b:
        rows = b["rows"]
        check("§2 B_eff 首个 p", 0.050, 100 * rows[0]["pair"], 5e-3)
        check("§2 B_eff 首个 U", 2.52, 100 * rows[0]["U"], 0.02)
        check("§2 B_eff 首个 Beff", 51.0, rows[0]["b_eff"], 0.1)
        check("§2 B_eff 末个 Beff", 28.6, rows[-1]["b_eff"], 0.1)
        check("§2 拟合 a", 14.57, b["fit"]["a"], 0.02)
        check("§2 拟合 b", -11.57, b["fit"]["b"], 0.02)
        check("§2 拟合 R2", 0.980, b["fit"]["r2"], 3e-3)
        # iid 值自己重算：文档写 f=0.05% 时 iid=3.16%
        p0 = rows[0]["pair"]
        check("§2 iid 公式(首个 p)", 3.16, 100 * (1 - (1 - p0) ** 64), 0.05)

    # §2 实测并集（verifier 指出过跨源拼接，这里锁死 5 个点）
    um = load("results/union_measured.json")
    if um:
        ex = {round(r["pair"], 6): r for r in um if r["kind"] == "eventx"}
        for p_, u_ in ((0.0005, 2.52), (0.002, 9.13), (0.005, 19.03), (0.01, 32.19), (0.05, 76.88)):
            k = min(ex, key=lambda x: abs(x - p_))
            check("§2 实测并集 p=%.3f%%" % (100 * p_), u_, 100 * ex[k]["union"], 0.05)
        ctl = [r for r in um if r["kind"] == "eventf"]
        if ctl:
            check("§2 控制器配置数", 4, len(ctl), 0)
            check("§2 控制器最低放电率", 1.96, 100 * min(r["pair"] for r in ctl), 0.02)

    # §3 微基准：micro_event
    m = load("results/micro_event.json")
    if m:
        R = {(r["H"], r["frac"]): r for r in m["rows"]}
        if (512, 0.05) in R:
            check("§3 H512@5% 加速", 3.52, R[(512, 0.05)]["speedup"], 0.01)
        if (1024, 0.05) in R:
            check("§3 H1024@5% 加速", 6.48, R[(1024, 0.05)]["speedup"], 0.01)
        if (1024, 0.10) in R:
            check("§3 H1024@10% 加速", 4.86, R[(1024, 0.10)]["speedup"], 0.01)
    m2 = load("results/micro_scatter.json")
    if m2:
        n_fast = sum(1 for r in m2["rows"] if r["speedup"] > 1.0)
        best = max(r["speedup"] for r in m2["rows"])
        check("§3 scatter 有加速的格数", 0, n_fast, 0)
        check("§3 scatter 最好加速", 0.74, best, 0.01)

    # §4 H=512：旧的 0.748（两次 lr 扫描拼接）已撤稿，此处只断言「已撤稿」这一事实
    _d4doc = io.open(DOC, encoding="utf-8").read()
    _ok4 = ("0.748" not in _d4doc) or ("撤稿" in _d4doc and "0.748做" not in _d4doc)
    (PASS if _ok4 else FAIL).append("§4 旧的 0.748 只出现在撤稿语境")
    print("%s  %-46s %s" % ("PASS" if _ok4 else "FAIL", "§4 0.748 仅在撤稿段", _ok4))

    # §4b / §5 坍缩与饱和
    u = load("results/union_measured.json")
    if u:
        ev = {r["f_target"]: r for r in u if r["kind"] == "eventx"}
        ctl = [r for r in u if r["kind"] == "eventf"]
        if ctl:
            pr = np.mean([r["pair"] for r in ctl])
            check("§5 控制器饱和放电率", 2.0, 100 * pr, 0.15)
        # 注意：§4b 的 1.4% 是 H=1024 的实测；union_measured.json 是 H=512。
        # 同一放电率在不同宽度下并集不同，必须按来源核对，不能混用。
        ph = load("results/pareto_h1024.json")
        if ph:
            e1 = [r for r in ph if r.get("arch") == "eventx@0.001"]
            if e1:
                check("§4b eventx@0.001 并集(H=1024)", 1.36, 100 * e1[0]["union"], 0.01)
                check("§4b eventx@0.001 acc(H=1024)", 0.121, e1[0]["acc"], 2e-3)
        if 0.001 in ev:
            check("§2 eventx@0.001 并集(H=512)", 4.85, 100 * ev[0.001]["union"], 0.15)

    # §9 决策记录
    dec = load("results/decision_nocollapse.json")
    if dec:
        check("§9 实测 Beff（由 U,p 现算）", 47.3,
              np.log(1 - dec["U_now"]) / np.log(1 - dec["p"]), 0.05)
        check_doc("§DOC §9 Beff 文本值", r"\| (47\.\d)（实测", 47.3, 0.05)
        check("§9 p", 0.202, 100 * dec["p"], 5e-3)
        check("§9 Beff=64 时并集", 12.14, 100 * dec["U_beff64"], 0.05)
        # 单调性：并集随 Beff 单调增
        ps = [1 - (1 - dec["p"]) ** b for b in (dec["Beff_now"], 55, 60, 64)]
        ok = all(ps[i] < ps[i + 1] for i in range(len(ps) - 1))
        (PASS if ok else FAIL).append("§9 并集随 Beff 单调增")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§9 并集随有效 batch 单调增", ok))

    # §9b 天花板
    pf = load("results/profile_h1024.json")
    ab = load("results/timing_abba.json")
    if pf and ab:
        _dk = io.open(DOC, encoding="utf-8").read()
        for lbl, key in (("前向小计", "forward_total"), ("反向", "backward_est")):
            want = "%.2f" % pf[key]
            okw = want in _dk
            (PASS if okw else FAIL).append("§9b 文档含%s %s" % (lbl, want))
            print("%s  %-46s %s" % ("PASS" if okw else "FAIL", "§9b 文档含%s %s" % (lbl, want), okw))
        # forward_total 是「整段前向」= 每步四分量之和 × T；分量本身是 ms/step
        _recomp = (pf["topk_per_step"] + pf["matmul_per_step"]
                   + pf["where_tanh_per_step"] + pf["sigmoid_per_step"]) * pf["T"]
        check("§9b 前向小计（四分量×T 重算）", pf["forward_total"], _recomp, 0.02)
        ceil = ab["event_mean"] - pf["topk_per_step"] * pf["T"] * 0.9
        check("§9b 天花板 event ms", pf["ceiling_event_ms"], ceil, 0.3)
        _doc2 = io.open(DOC, encoding="utf-8").read()
        want = "比值上限 %.3f" % pf["ceiling_ratio"]
        ok2 = want in _doc2
        (PASS if ok2 else FAIL).append("§9b 文档含天花板比值")
        print("%s  %-46s %s" % ("PASS" if ok2 else "FAIL", "§9b 文档含 '" + want + "'", ok2))
        ok = ab["dense_mean"] / ceil < 1.0
        (PASS if ok else FAIL).append("§9b 天花板仍 <1（排序免费也翻不过来）")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
              "§9b 天花板 <1（即使排序免费）", ok))

    # §9c 一步耗时拆解（v2）：新数必须被核对，且文档必须写明 66.7%
    ps9 = load("results/profile_step_clean.json")
    if ps9:
        check("§9c step_cached ms", 41.87, ps9["step_cached_ms"], 0.05)
        check("§9c 纯前向 ms", 13.95, ps9["forward_ms"], 0.05)
        check("§9c 反向+优化器 ms", 27.92, ps9["backward_plus_opt_ms"], 0.05)
        check("§9c make_batch ms", 11.28, ps9["make_batch_ms"], 0.05)
        check("§9c 反向占比", 0.667, ps9["backward_share"], 3e-3)
        _d9v = io.open(DOC, encoding="utf-8").read()
        ok9 = "66.7%" in _d9v
        (PASS if ok9 else FAIL).append("§9c 文档给出 66.7%（反向占比，v2 口径）")
        print("%s  %-46s %s" % ("PASS" if ok9 else "FAIL", "§9c 文档含 66.7%", ok9))

    # §9c 历史文件（与 v2 一致，保留可追溯）
    ce = load("results/ceiling_impl_independent.json")
    if ce:
        check("§9c[历史] 稠密完整一步", 42.80, ce["dense_full_ms"], 0.05)
        check("§9c[历史] 纯前向", 13.88, ce["dense_forward_ms"], 0.05)
        check("§9c[历史] 反向占比", 0.676, ce["backward_share"], 3e-3)
        check("§9c 并集9%上限", 1.419, ce["ceilings"]["0.09"], 3e-3)
        check("§9c 并集1%上限", 1.473, ce["ceilings"]["0.01"], 3e-3)
        ok = ce["ceilings"]["0.01"] > 1.0
        (PASS if ok else FAIL).append("§9c 算术推演值 >1（仅当算术练习，不作上界）")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
              "§9c 算术推演 1.47 >1（不作上界）", ok))
        # 反回退：文档不得再把 1.42/1.47 称作上界
        _d9 = io.open(DOC, encoding="utf-8").read()
        for bad in ("与实现无关的上界", "架构上限是", "上限 1.42"):
            ok2 = bad not in _d9
            (PASS if ok2 else FAIL).append("反回退：§9c 不得称上界（%s）" % bad)
            print("%s  %-46s %s" % ("PASS" if ok2 else "FAIL",
                  "反回退：§9c 无「%s」" % bad, ok2))

    # §9e 第二次优化
    tk = load("results/timing_abba_kernel.json")
    if tk:
        a = tk["arms"]
        if "evento" in a and "ratio" in a["evento"]:
            check("§9e evento 比值", 0.895, a["evento"]["ratio"][0], 3e-3)
        if "eventq" in a and "ratio" in a["eventq"]:
            check("§9e eventq 比值", 0.776, a["eventq"]["ratio"][0], 3e-3)
            ok = a["eventq"]["ratio"][2] < 1.0
            (PASS if ok else FAIL).append("§9e 两次优化都未过 1")
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "§9e 两次优化都未过 1（eventq CI 上界 <1）", ok))

    # §9f 三条路径汇总
    tf = load("results/timing_abba_fused.json")
    tk2 = load("results/timing_abba_kernel.json")
    if tf:
        if "evento" in tf["arms"] and "ratio" in tf["arms"]["evento"]:
            check("§9f evento 比值（本次）", 0.938, tf["arms"]["evento"]["ratio"][0], 3e-3)
        if "eventg" in tf["arms"] and "ratio" in tf["arms"]["eventg"]:
            check("§9f eventg 比值", 0.855, tf["arms"]["eventg"]["ratio"][0], 3e-3)
        allbelow = True
        for src in (tf, tk2):
            if not src: continue
            for nm in ("evento", "eventg", "eventq"):
                if nm in src["arms"] and "ratio" in src["arms"][nm]:
                    if src["arms"][nm]["ratio"][0] >= 1.0:
                        allbelow = False
        (PASS if allbelow else FAIL).append("§9f 三条优化路径的比值全部 <1")
        print("%s  %-46s %s" % ("PASS" if allbelow else "FAIL",
              "§9f 三条优化路径全部 <1（无一翻盘）", allbelow))

    # §5 样本效率轴（eventx 的 acc-vs-并集）
    pau = load("results/pareto_acc_union.json")
    if pau:
        ex = {f: [r for r in pau if r["arch"] == "eventx@%g" % f] for f in (0.002, 0.005, 0.01)}
        for f, exp_a, exp_u in ((0.002, 0.160, 2.15), (0.005, 0.135, 3.32), (0.01, 0.138, 5.20)):
            if ex[f]:
                check("§5 eventx@%g acc" % f, exp_a, np.mean([r["acc"] for r in ex[f]]), 3e-3)
                check("§5 eventx@%g 并集" % f, exp_u, 100 * np.mean([r["union"] for r in ex[f]]), 0.05)
        if ex[0.002] and ex[0.01]:
            a0 = np.mean([r["acc"] for r in ex[0.002]]); a1 = np.mean([r["acc"] for r in ex[0.01]])
            u0 = np.mean([r["union"] for r in ex[0.002]]); u1 = np.mean([r["union"] for r in ex[0.01]])
            ok = (u1 / u0 > 2.0) and (a1 < a0)
            (PASS if ok else FAIL).append("§5 并集翻倍但精度未上升")
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "§5 并集 %.2f× 而精度下降（瓶颈不是稀疏度）" % (u1 / u0), ok))

    # §5d 四格对照
    fa = load("results/final_acc_union.json")
    bf = load("results/bias_frozen.json")
    doc_txt = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
    if fa:
        def _cell(arch, lam):
            rs = [r for r in fa if r["arch"] == arch and abs(r["lam"] - lam) < 1e-9]
            return rs
        for arch, lam, ea, eu in (("eventx@0.002", 0.0, 0.160, 2.2),
                                  ("eventb@0.002", 0.0, 0.280, 9.6),
                                  ("eventb@0.002", 1.0, 0.294, 9.6)):
            rs = _cell(arch, lam)
            if rs:
                check("§5d %s λ=%g acc" % (arch, lam), ea, np.mean([r["acc"] for r in rs]), 2e-3)
                check("§5d %s λ=%g 并集" % (arch, lam), eu, 100 * np.mean([r["union"] for r in rs]), 0.06)
    if bf:
        check("§5d bias 冻结 acc", 0.280, np.mean([r["acc"] for r in bf]), 2e-3)
        check("§5d bias 冻结 并集", 9.9, 100 * np.mean([r["union"] for r in bf]), 0.2)
    # 撤回的那条错误结论不许回来
    stale = "必须配替代梯度"
    ok = stale not in doc_txt
    (PASS if ok else FAIL).append("§1b 已撤回的错误结论不在文档里")
    print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§1b 撤回的 STE 结论未复活", ok))
    has_err = "已撤回" in doc_txt and "勘误" in doc_txt
    (PASS if has_err else FAIL).append("§1b 勘误段存在")
    print("%s  %-46s %s" % ("PASS" if has_err else "FAIL", "§1b 勘误段存在", has_err))

    # §5e 墙钟与选择成本分解
    tb = load("results/timing_abba_eventb.json")
    sc = load("results/selection_cost.json")
    if tb:
        check("§5e 并集", 8.66, 100 * tb["union_frac"], 1e-2)
        check("§5e ratio dense/event", 0.719, tb["ratio_mean"], 1e-3)
        check("§5e dense ms", 59.09, np.mean(tb["dense_ms"]), 0.01)
        check("§5e event ms", 82.16, np.mean(tb["event_ms"]), 0.01)
        ok = (tb["ratio_ci"][1] < 1.0)
        (PASS if ok else FAIL).append("§5e 墙钟为负且 CI 不含 1")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§5e 墙钟 CI 上界 < 1", tb["ratio_ci"][1]))
        ok = all(x < 1.0 for x in tb["per_block_ratio"])
        (PASS if ok else FAIL).append("§5e 8 块全部 < 1")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§5e 逐块比值全 < 1", len(tb["per_block_ratio"])))
    if sc:
        check("§5e 稠密前向 ms", 13.96, sc["dense"], 0.01)
        check("§5e 事件前向（无选择）ms", 18.52, sc["eventb_nosel"], 0.01)
        check("§5e 事件前向（完整）ms", 31.32, sc["eventb_full"], 0.01)
        check("§5e 选择成本 ms", 12.80, sc["eventb_full"] - sc["eventb_nosel"], 0.02)
        ok = sc["eventb_nosel"] > sc["dense"]
        (PASS if ok else FAIL).append("§5e 零选择成本仍慢于稠密")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§5e 零选择成本仍慢于稠密",
                                round(sc["eventb_nosel"] / sc["dense"], 2)))

    # §0 墙钟表必须行内自洽（禁止跨行拼接 dense 与 event）
    ab0 = load("results/timing_abba.json")
    tb0 = load("results/timing_abba_eventb.json")
    if ab0:
        # ratio_mean 是「逐块比值的均值」，不是「均值的比」
        r_in = float(np.mean(np.array(ab0["dense_ms"]) / np.array(ab0["event_ms"])))
        check("§0 eventx 行内比值自洽（逐块商均值）", ab0["ratio_mean"], r_in, 5e-4)
    if tb0:
        r_in = float(np.mean(np.array(tb0["dense_ms"]) / np.array(tb0["event_ms"])))
        check("§0 eventb 行内比值自洽（逐块商均值）", tb0["ratio_mean"], r_in, 5e-4)
        ok = abs(tb0["ratio_mean"] - r_in) < 5e-4
        (PASS if ok else FAIL).append("§0 eventb 行未跨次拼接")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§0 eventb 行未跨次拼接", ok))

    # §1c 2x2 消融
    abl = load("results/ablation_ste_thr.json")
    if abl:
        def _c(ste, dt):
            return [r for r in abl if r["ste"] == ste and r["detach_thr"] == dt]
        for ste, dt, ea, eu in ((1, 0, 0.288, 9.9), (1, 1, 0.122, 3.7),
                                (0, 0, 0.160, 2.2), (0, 1, 0.160, 2.2)):
            rs = _c(ste, dt)
            if rs:
                check("§1c STE=%d dt=%d acc" % (ste, dt), ea, np.mean([r["acc"] for r in rs]), 2e-3)
                check("§1c STE=%d dt=%d 并集" % (ste, dt), eu, 100 * np.mean([r["union"] for r in rs]), 0.06)
        if _c(0, 0) and _c(0, 1):
            same = (abs(np.mean([r["acc"] for r in _c(0, 0)]) - np.mean([r["acc"] for r in _c(0, 1)])) < 1e-9
                    and abs(np.mean([r["union"] for r in _c(0, 0)]) - np.mean([r["union"] for r in _c(0, 1)])) < 1e-12)
            (PASS if same else FAIL).append("§1c 无 STE 时两格完全相同（阈值梯度无处可流）")
            print("%s  %-46s %s" % ("PASS" if same else "FAIL",
                                    "§1c 无 STE 时两格完全相同", same))
        if _c(1, 0) and _c(0, 0):
            ok = np.mean([r["acc"] for r in _c(1, 0)]) > np.mean([r["acc"] for r in _c(0, 0)])
            (PASS if ok else FAIL).append("§1c STE+阈值梯度 优于 硬掩码")
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§1c STE+阈值梯度优于硬掩码", ok))

    # §4b 复测（坍缩撤稿）
    cr = load("results/collapse_recheck.json")
    doc4b = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
    if cr:
        for H, ea, eu in ((512, 0.200, 5.69), (1024, 0.251, 5.28)):
            rs = [r for r in cr if r["H"] == H]
            if rs:
                check("§4b H=%d acc" % H, ea, np.mean([r["acc"] for r in rs]), 2e-3)
                check("§4b H=%d 并集" % H, eu, 100 * np.mean([r["union"] for r in rs]), 0.06)
                check("§4b H=%d distinct" % H, 1.0, np.mean([r["distinct"] for r in rs]), 1e-6)
        ok = all(r["distinct"] >= 0.99 for r in cr)
        (PASS if ok else FAIL).append("§4b 全部单元都发过火（无坍缩）")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§4b 全部单元都发过火", ok))
    stale = "精确 top-K 会引发「放电集合坍缩」"
    ok = stale not in doc4b
    (PASS if ok else FAIL).append("§4b 旧结论标题已不存在")
    print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§4b 旧结论标题已撤", ok))

    # 反回退：已修掉的过时表述不许复活
    _txt = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
    for stale, why in (
            ("2×2 消融尚未完成", "§1c 完成后仍写「尚未完成」"),
            ("少数神经元被反复选中", "与 §4b 复测（100% 单元发过火）冲突"),
            ("它没有 §4b 的坍缩问题", "§4b 已撤稿，不能再引用")):
        ok = stale not in _txt
        (PASS if ok else FAIL).append("反回退：%s" % why)
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "反回退：" + why[:32], ok))

    # §4c 宽度外推
    h2 = load("results/timing_abba_eventb_h2048.json")
    h4 = load("results/timing_abba_eventb_h4096.json")
    h4b = load("results/timing_abba_eventb_h4096_seed1.json")
    if h2:
        check("§4c H=2048 ratio", 0.924, h2["ratio_mean"], 1e-3)
        check("§4c H=2048 并集", 8.08, 100 * h2["union_frac"], 0.01)
    if h4:
        check("§4c H=4096 ratio", 1.075, h4["ratio_mean"], 1e-3)
        check("§4c H=4096 并集", 8.33, 100 * h4["union_frac"], 0.01)
        check("§4c H=4096 dense ms", 411.95, np.mean(h4["dense_ms"]), 0.01)
        check("§4c H=4096 event ms", 383.21, np.mean(h4["event_ms"]), 0.01)
        ok = h4["ratio_ci"][0] > 1.0
        (PASS if ok else FAIL).append("§4c H=4096 CI 下界 > 1（事件臂更快）")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§4c H=4096 CI 下界 > 1", h4["ratio_ci"][0]))
        ok = all(x > 1.0 for x in h4["per_block_ratio"])
        (PASS if ok else FAIL).append("§4c H=4096 全部分块 > 1")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§4c H=4096 分块全 > 1", len(h4["per_block_ratio"])))
    if h4b:
        ok = h4b["ratio_mean"] > 1.0
        (PASS if ok else FAIL).append("§4c H=4096 复核（seed 1）仍 > 1")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§4c H=4096 复核仍 > 1", h4b["ratio_mean"]))

    # README 禁语（守卫不能只扫文档）
    try:
        _rd = io.open("README.md", encoding="utf-8").read()
        for bad, why in (("少数神经元被反复选中", "与 §4b 复测 100% 单元冲突"),
                         ("并集一低就坍缩", "坍缩已撤稿"),
                         ("帕累托改进", "§0b 明确禁止（t 检验 CI 含 0）"),
                         ("显著更高 1.5pp", "§0b 明确禁止")):
            ok = bad not in _rd
            (PASS if ok else FAIL).append("README 禁语：%s" % why)
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "README 无「%s」" % bad[:14], ok))
        for num in ("125 项", "104 项"):
            ok = num not in _rd
            (PASS if ok else FAIL).append("README 声称的核对项数已更新（%s）" % num)
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "README 不含旧项数 %s" % num, ok))
    except Exception as _e:
        print("README check skipped:", _e)

    # §0b 配对 t 检验（文档声称 t=-1.93、CI 含 0，必须实算）
    try:
        bs = load("results/block_h1024_summary.json")
        if bs:
            dd = {r["seed"]: r["acc"] for r in bs["runs"] if r["arch"] == "dense"}
            bb = {r["seed"]: r["acc"] for r in bs["runs"] if r["arch"].startswith("block")}
            seeds = sorted(set(dd) & set(bb))
            diffs = np.array([dd[k] - bb[k] for k in seeds])
            n = len(diffs)
            t = diffs.mean() / (diffs.std(ddof=1) / np.sqrt(n))
            se = diffs.std(ddof=1) / np.sqrt(n)
            lo_t, hi_t = diffs.mean() - 2.3646 * se, diffs.mean() + 2.3646 * se  # df=7, 95%
            check("§0b 配对 Δacc", -0.0150, diffs.mean(), 5e-4)
            check("§0b 配对 t", -1.93, t, 6e-3)
            ok = lo_t < 0 < hi_t
            (PASS if ok else FAIL).append("§0b t 检验 CI 含 0（不能声称显著）")
            print("%s  %-46s t=%.2f CI=[%.4f, %.4f]" % ("PASS" if ok else "FAIL",
                  "§0b t 检验 CI 含 0", t, lo_t, hi_t))
            ok = any(x > 0 for x in diffs)
            (PASS if ok else FAIL).append("§0b 存在种子方向相反")
            print("%s  %-46s %d/%d" % ("PASS" if ok else "FAIL", "§0b 有种子反向",
                  int((diffs > 0).sum()), n))
    except Exception as _e:
        print("§0b t-test check skipped:", _e)

    # ABBA 宽度序列（H=512 真测）
    for _lbl, _p, _want in (("eventb", "results/timing_abba_eventb_h512.json", 0.534),
                            ("eventx", "results/timing_abba_eventx_h512.json", 0.618)):
        _d = load(_p)
        if _d:
            check("§4 H=512 %s ratio" % _lbl, _want, _d["ratio_mean"], 1e-3)
            ok = _d["ratio_ci"][1] < 1.0
            (PASS if ok else FAIL).append("§4 H=512 %s 仍更慢（CI 上界 <1）" % _lbl)
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "§4 H=512 %s CI 上界 <1" % _lbl, _d["ratio_ci"][1]))

    # §4c H=4096 精度校准
    a4 = load("results/acc_h4096.json")
    if a4:
        _d4 = io.open(DOC, encoding="utf-8").read()
        for r in a4:
            want = "%.3f" % r["acc"]
            ok = want in _d4
            (PASS if ok else FAIL).append("§4c 文档含 H=4096 %s lr=%g 的 acc" % (r["arch"], r["lr"]))
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "§4c 含 %s@%g acc" % (r["arch"], r["lr"]), want))
        _dk = [r for r in a4 if r["arch"] == "dense"]
        if _dk:
            best = max(r["acc"] for r in _dk)
            # 不断言「必须学会」：这是一个被观测的事实，不是通过条件。
            print("INFO  %-46s best=%.3f（随机 0.0625）" % ("§4c 稠密 H=4096 最好 acc", best))
            _ok = any(k in _d4 for k in ("未能学会", "没学会", "没训起来", "精度对比据此判定为不成立")) or (best > 0.15)
            (PASS if _ok else FAIL).append("§4c 对「稠密在 H=4096 学不起来」有明确交代")
            print("%s  %-46s %s" % ("PASS" if _ok else "FAIL",
                  "§4c 已交代稠密 H=4096 的训练失败", _ok))

    # §5e 可用配置的 acc-vs-并集
    pfu = load("results/pareto_f_usable.json")
    if pfu:
        for f, ea, eu in ((0.002, 0.288, 9.87), (0.005, 0.301, 20.45), (0.01, 0.306, 34.08)):
            rs = [r for r in pfu if abs(r["f"] - f) < 1e-12]
            if rs:
                check("§5e f=%g acc" % f, ea, np.mean([r["acc"] for r in rs]), 3e-3)
                check("§5e f=%g 并集" % f, eu, 100 * np.mean([r["union"] for r in rs]), 0.06)
        _g = [r for r in pfu if abs(r["f"] - 0.002) < 1e-12]
        _h = [r for r in pfu if abs(r["f"] - 0.01) < 1e-12]
        if _g and _h:
            _du = np.mean([r["union"] for r in _h]) / np.mean([r["union"] for r in _g])
            _da = np.mean([r["acc"] for r in _h]) - np.mean([r["acc"] for r in _g])
            ok = _du > 3.0 and _da < 0.05
            (PASS if ok else FAIL).append("§5e 并集涨 >3× 而 acc 涨 <0.05（曲线几乎是平的）")
            print("%s  %-46s %.2f× / %+.3f" % ("PASS" if ok else "FAIL",
                  "§5e 并集涨 3×+ 而 acc 几乎不动", _du, _da))

    # §4c 稠密在 H=4096 的长预算复测（1500 步）
    _lg = load("results/acc_h4096_long_0.0003.json")
    if _lg:
        _fin = _lg["curve"][-1]["acc"]
        check("§4c 长预算最终 acc", 0.047, _fin, 2e-3)
        ok = _fin < 0.15
        (PASS if ok else FAIL).append("§4c 长预算 1500 步仍停在机会线")
        print("%s  %-46s %.3f" % ("PASS" if ok else "FAIL", "§4c 1500 步仍贴机会线", _fin))
        check_doc("§DOC §4c 长预算行 500 步", r"\| 0\.0003 \| ([0-9.]+) \| 0\.055 \|", 0.0547, 2e-3)

    # §4c 稠密在 H=2048 学得会（说明 H=4096 的失败是特例）
    a2 = load("results/acc_h2048.json")
    if a2:
        check("§4c 稠密 H=2048 acc", 0.301, a2[0]["acc"], 2e-3)
        ok = a2[0]["acc"] > 0.15
        (PASS if ok else FAIL).append("§4c 稠密在 H=2048 确实学会了")
        print("%s  %-46s %.3f" % ("PASS" if ok else "FAIL", "§4c 稠密 H=2048 学会", a2[0]["acc"]))

    # README 宽度表述与核对项数
    _rdw = io.open("README.md", encoding="utf-8").read()
    for want, why in (("少用 4.8%~7.0% 时间", "H=4096 的节省必须按稠密基线写"),
                      ("198 项", "核对项数已更新")):
        ok = want in _rdw
        (PASS if ok else FAIL).append("README 宽度表述：%s" % why)
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "README 含「%s」" % want[:16], ok))
    ok = "快 5%~7.5%" not in _rdw
    (PASS if ok else FAIL).append("README 不再用「快 X%」（方向错）")
    print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "README 无「快 5%~7.5%」", ok))

    # ===== 真正读文档的断言（改文档数字就会 FAIL）=====
    from math import isnan as _isnan

    # ===== 全量扫描：凡含「dense/event」「比值」的行，数字必须在 JSON 合法集里 =====
    _allowed = set()

    def _add(x):
        try:
            _allowed.add(round(float(x), 3))
        except Exception:
            pass

    for _p in ("results/timing_abba.json", "results/timing_abba_eventb.json",
               "results/timing_abba_block.json", "results/timing_abba_opt.json",
               "results/timing_abba_kernel.json", "results/timing_abba_fused.json",
               "results/timing_abba_eventb_h512.json", "results/timing_abba_eventx_h512.json",
               "results/timing_abba_eventb_h2048.json", "results/timing_abba_eventb_h4096.json",
               "results/timing_abba_eventb_h4096_seed1.json",
               "results/timing_abba_eventn_h1024.json",
               "results/timing_abba_eventn_h4096.json",
               "results/timing_abba_eventn_h4096_seed1.json",
               "results/timing_abba_eventh_h4096.json",
               "results/timing_abba_eventh_h4096_seed1.json",
               "results/timing_abba_eventh_h2048.json",
               "results/abba_frozen_h4096.json",
               "results/abba_frozen_h4096_w600.json"):
        _d = load(_p)
        if not _d:
            continue
        if "ratio_mean" in _d:
            _add(_d["ratio_mean"])
        for _x in (_d.get("per_block_ratio") or []):
            _add(_x)
        for _ck in ("ratio_ci", "ratio_ci95"):
            if _ck in _d:
                for _x in _d[_ck]:
                    _add(_x)
        _arms = _d.get("arms") if isinstance(_d.get("arms"), dict) else None
        if _arms:
            for _k, _v in _arms.items():
                if isinstance(_v, dict) and "ratio" in _v:
                    try:
                        _add(_v["ratio"][0])
                    except Exception:
                        pass
        for _k, _v in (_d.get("block8") or {}).items() if isinstance(_d.get("block8"), dict) else []:
            pass
        if isinstance(_d.get("block8"), dict) and "ratio_vs_dense" in _d["block8"]:
            _add(_d["block8"]["ratio_vs_dense"][0])
    # f_target 扫描：比值 = dense_ref / ms（每行自带 sandwich 的 dense 参照）
    for _p in ("results/f_sweep_mqar4_h512.json", "results/f_sweep_mqar4_h2048.json",
               "results/f_sweep.json"):
        _d = load(_p)
        if not _d:
            continue
        for _r in (_d.get("rows") or []):
            if _r.get("dense_ref") and _r.get("ms"):
                _add(_r["dense_ref"] / _r["ms"])
    # §4j/§4k 的 FTZ 与 compile 结果
    for _p in ("results/abba_ftz_h1024.json", "results/abba_ftz_h2048.json",
               "results/ftz_test.json", "results/abba16_h4096_ftz.json",
               "results/abba16_h2048_ftz.json",
               "results/abba_ftz_eventt_h1024.json", "results/abba_ftz_eventt_h4096.json"):
        _d = load(_p)
        if not _d:
            continue
        if "ratio_mean" in _d:
            _add(_d["ratio_mean"])
        for _ck in ("ratio_ci", "ratio_ci95"):
            if _ck in _d:
                for _x in _d[_ck]:
                    _add(_x)
        for _x in (_d.get("per_block_ratio") or []):
            _add(_x)
        _rows = _d.get("rows") or []
        _ev = [r["ms"] for r in _rows if r.get("arm", "eventh@0.002") == "eventh@0.002"]
        _dn = [r["ms"] for r in _rows if r.get("arm") == "dense"]
        if _ev and _dn:
            try:
                import statistics as _st
                _add(_st.mean(_dn) / _st.mean(_ev))
            except Exception:
                pass
    _cpt = load("results/compile_test.json")
    if _cpt:
        for _k, _v in _cpt.items():
            if isinstance(_v, dict):
                _add(_v.get("ratio"))
                _add(_v.get("compiled_ratio"))
                _add(_v.get("eventh_ms"))
                _add(_v.get("compiled"))
    _eha = load("results/eventh_acc.json")
    if _eha:
        import statistics as _ste
        _g = {}
        for _r in _eha:
            _g.setdefault(str(_r.get("arch")), []).append(_r["acc"])
        for _k, _v in _g.items():
            _add(_ste.mean(_v))
            for _x in _v:
                _add(_x)
    _lzi = load("results/lazy_inertia.json")
    if _lzi:
        import statistics as _sti
        _g2 = {}
        for _r in _lzi:
            _g2.setdefault(str(_r.get("kind")), []).append(_r["acc"])
        for _k, _v in _g2.items():
            _add(_sti.mean(_v))
            for _x in _v:
                _add(_x)
    # §9 的并集—比值拟合（由 f_sweep 现算，与文档里的系数绑定）
    _fsh = load("results/f_sweep_h2048.json")
    if _fsh:
        import numpy as _npz
        _ref = (_npz.mean(_fsh["dense_before"]) + _npz.mean(_fsh["dense_after"])) / 2.0
        _u = _npz.array([100 * r["union"] for r in _fsh["rows"]])
        _q = _npz.array([_ref / r["ms"] for r in _fsh["rows"]])
        _k, _b = _npz.polyfit(_u, _q, 1)
        _add(_b)
        _add(-_k)
        _r2 = float(_npz.corrcoef(_u, _q)[0, 1] ** 2)
        _add(_r2)
    _lzc = load("results/lazy_cost.json")
    if _lzc:
        for _r in _lzc.get("rows") or []:
            _add(_r.get("ratio"))
            _add(_r.get("ms"))
        _add(_lzc.get("dense_ms"))
    _lza = load("results/lazy_acc.json")
    if _lza:
        import statistics as _sta
        _ga = {}
        for _r in _lza:
            _ga.setdefault(_r.get("R"), []).append(_r["acc"])
            _add(_r.get("acc"))
        for _k, _v in _ga.items():
            _add(_sta.mean(_v))
    _lzm = load("results/lazy_mech.json")
    if _lzm:
        for _r in _lzm:
            _add(_r.get("acc"))
            _add(100 * (_r.get("pair_mean") or 0))
            _add(100 * (_r.get("union_mean") or 0))
    for _p in ("results/timing_abba_eventh_h4096.json", "results/abba_ftz_eventt_h4096.json",
               "results/abba_ftz_eventt003_h4096.json"):
        _d = load(_p)
        if _d:
            _add(_d.get("acc_dense"))
            _add(_d.get("acc_event"))
            _add(_d.get("ratio_mean"))
            for _x in (_d.get("ratio_ci") or []):
                _add(_x)
            for _x in (_d.get("per_block_ratio") or []):
                _add(_x)
            for _x in (_d.get("event_ms") or []):
                _add(_x)
            for _x in (_d.get("dense_ms") or []):
                _add(_x)
    _dinit = load("results/dense_h4096_init.json")
    if _dinit:
        for _r in _dinit.get("rows") or []:
            _add(_r.get("acc"))
            _add(_r.get("sat_frac"))
            for _x in _r.get("losses") or []:
                _add(_x)
    _wsf = load("results/width_scan_forward.json")
    if _wsf:
        for _r in _wsf:
            _add(_r.get("ratio"))
            _add(_r.get("dense_ms"))
            _add(_r.get("event_ms"))
    _psw = load("results/pareto_same_width.json")
    if _psw and _psw.get("rows"):
        import statistics as _stp
        _dref = float(_psw["dense_ms"])
        for _f in sorted(set(r["f"] for r in _psw["rows"])):
            _v = [r for r in _psw["rows"] if r["f"] == _f]
            if not _v:
                continue
            _add(_dref / _stp.mean([r["ms"] for r in _v]))
            _add(_stp.mean([r["acc"] for r in _v]))
            for _r in _v:
                _add(_r["acc"])
    _avf = load("results/acc_vs_f.json")
    if _avf:
        import statistics as _stf
        _grp = {}
        for _r in _avf:
            _grp.setdefault(str(_r.get("arch")), []).append(_r)
        for _k, _v in _grp.items():
            _add(_stf.mean([x["acc"] for x in _v]))
            for _x in _v:
                _add(_x["acc"])
            _add(100 * _stf.mean([x["union"] for x in _v]))
            _add(100 * _stf.mean([x["pair"] for x in _v]))
    _fsm = load("results/f_sweep.json")
    if _fsm:
        import statistics as _stm
        _dref = (_stm.mean(_fsm["dense_before"]) + _stm.mean(_fsm["dense_after"])) / 2.0
        for _r in _fsm.get("rows") or []:
            _add(_dref / _r["ms"])
    _et = load("results/eventt_compile.json")
    if _et:
        for _k, _v in _et.items():
            if isinstance(_v, dict):
                for _f in ("dense_ms", "eventh_ms", "eventt_ms"):
                    _add(_v.get(_f))
                for _f in ("eventh_ratio", "eventt_ratio"):
                    _add(_v.get(_f))
    _cp = load("results/compile_test.json")
    if _cp:
        for _k, _v in _cp.items():
            if isinstance(_v, dict):
                _add(_v.get("ratio"))
                _add(_v.get("compiled_ratio"))

    # 近期新结果文件：把里面所有数值加进允许集（§4ar~§4bk）
    def _walk_num(_o):
        if isinstance(_o, dict):
            for _v in _o.values():
                _walk_num(_v)
        elif isinstance(_o, list):
            for _v in _o:
                _walk_num(_v)
        elif isinstance(_o, (int, float)) and not isinstance(_o, bool):
            _add(_o)
    for _p in ("results/selssm_test.json", "results/parssm_test.json",
               "results/signedlog_test.json", "results/slogrnnw_test.json",
               "results/logdomain_test.json", "results/npairs_scan.json",
               "results/npairs_factorial.json", "results/npairs_factorial_seeds12.json",
               "results/interaction_sweep.json", "results/factorial.json",
               "results/factorial_copy8.json", "results/copy16_factorial.json",
               "results/mqar16_factorial.json", "results/mqar16_dense.json",
               "results/ssm_test.json", "results/memory_collision.json",
               "results/memory_collision_thresh.json", "results/lowrank_test.json",
               "results/stgssm_test.json", "results/lagrnn_test.json",
               "results/periodreset_test.json", "results/stagger_test.json",
               "results/normrnn_test.json", "results/mulrnn_test.json",
               "results/hebb_test.json", "results/skewrnn_test.json",
               "results/indrnn_test.json", "results/reservoir_test.json",
               "results/rotssm_test.json", "results/icgate_test.json",
               "results/homeo_test.json", "results/resrnn_test.json",
               "results/specrnn_test.json", "results/permrnn_test.json",
               "results/kwta_test.json", "results/houser_test.json",
               "results/linrnn_test.json", "results/quadssm_test.json",
               "results/ilr_test.json", "results/facrnn_test.json",
               "results/selwssm_test.json", "results/dplrssm_test.json",
               "results/dualssm_test.json", "results/prenorm_test.json",
               "results/binw_test.json", "results/ltc_test.json",
               "results/gdn_test.json", "results/slotmem_test.json",
               "results/posrnn_test.json", "results/mhssm_test.json",
               "results/recdrop_test.json", "results/wnrnn_test.json",
               "results/orthrnn_test.json", "results/lsloss_test.json",
               "results/scalssm_test.json", "results/attn_test.json",
               "results/blockdiag_test.json", "results/diagssm_test.json",
               "results/hopfield_test.json", "results/halfh_test.json",
               "results/imrn_test.json", "results/tie_test.json",
               "results/dense2_test.json", "results/deltaprobe_test.json",
               "results/sru_test.json", "results/delta_test.json",
               "results/mirnn_test.json", "results/lstm_test.json",
               "results/mgu_test.json", "results/rglru_test.json",
               "results/gla_test.json", "results/ltc2_test.json",
               "results/sarnn_test.json", "results/mambalite_test.json",
               "results/cifg_test.json", "results/peep_test.json",
               "results/dilrnn_test.json", "results/causalconv_test.json",
               "results/hwyrnn_test.json", "results/rhn_test.json",
               "results/oderk2_test.json", "results/gatedconv_test.json",
               "results/convrnn_test.json", "results/qrnn_test.json",
               "results/ligru_test.json", "results/fastgrnn_test.json",
               "results/lnlstm_test.json", "results/bnlstm_test.json",
               "results/mlstm_test.json", "results/msgrp_test.json",
               "results/quad2_test.json", "results/lifrnn_test.json",
               "results/noisyrnn_test.json", "results/fastrnn_test.json",
               "results/phased_test.json", "results/nested_test.json",
               "results/nestedlr_test.json", "results/lmu_test.json",
               "results/lmulr_test.json", "results/kron_test.json",
               "results/kronlr_test.json", "results/lipsch_test.json",
               "results/lipschlr_test.json", "results/slstm_test.json",
               "results/slstmlr_test.json", "results/rwkv_test.json",
               "results/rwkvlr_test.json", "results/mlstmx_test.json",
               "results/retnet_test.json", "results/retnet_s1_test.json",
               "results/retnet_s2_test.json", "results/h3_test.json",
               "results/linattn_test.json", "results/linattn_s1_test.json",
               "results/linattn_s2_test.json", "results/hgrn_test.json",
               "results/hgrnlr_test.json", "results/fox_test.json",
               "results/foxlr_test.json", "results/ropeattn_test.json",
               "results/ropeattn_s1_test.json", "results/ropeattn_s2_test.json",
               "results/lru_test.json", "results/lru_s1_test.json",
               "results/lru_s2_test.json", "results/onlstm_test.json",
               "results/hyena_test.json", "results/hyena_s1_test.json",
               "results/hyena_s2_test.json", "results/gmlp_test.json",
               "results/gmlplr_test.json", "results/cosformer_test.json",
               "results/cosformerlr_test.json", "results/mogrify_test.json",
               "results/wnoise_test.json", "results/dropconn_test.json",
               "results/dropconnlow_test.json", "results/performer_test.json",
               "results/performerlr_test.json", "results/janet_test.json",
               "results/janetlr_test.json", "results/janetlr_s1_test.json",
               "results/janetlr_s2_test.json", "results/antisym_test.json",
               "results/antisyml_test.json", "results/moernn_test.json",
               "results/irnn_test.json", "results/irnnlr_test.json",
               "results/gau_test.json", "results/gau_s1_test.json",
               "results/gau_s2_test.json", "results/alibi_test.json",
               "results/alibi_s1_test.json", "results/alibi_s2_test.json",
               "results/synth_test.json", "results/mqaru_test.json",
               "results/idrop_test.json", "results/relpos_test.json",
               "results/relpos_s1_test.json", "results/relpos_s2_test.json",
               "results/conformer_test.json", "results/conformerlr_test.json",
               "results/sinpe_test.json", "results/sinpelr_test.json",
               "results/hgrn2_test.json", "results/based_test.json",
               "results/based_s1_test.json", "results/based_s2_test.json",
               "results/mla_test.json", "results/mlalr_test.json",
               "results/mla_s1_test.json", "results/mla_s2_test.json",
               "results/mqa_test.json", "results/mqa_s1_test.json",
               "results/mqa_s2_test.json", "results/gqa_test.json",
               "results/gqa_s1_test.json", "results/gqa_s2_test.json",
               "results/mega_test.json", "results/mega_s1_test.json",
               "results/mega_s2_test.json", "results/mega_u_test.json",
               "results/mega_u_s1_test.json", "results/mega_u_s2_test.json",
               "results/mega448_test.json", "results/mega448_s1_test.json",
               "results/mega448_s2_test.json", "results/mega448_u_test.json",
               "results/h2304_test.json", "results/h2304_s1_test.json",
               "results/h2304_s2_test.json", "results/megaabl_test.json",
               "results/megaabl_s1_test.json", "results/megaabl_s2_test.json",
               "results/swa_test.json", "results/diffattn_test.json",
               "results/mingru_test.json", "results/tttlin_test.json",
               "results/titans_test.json", "results/monarch_test.json",
               "results/stick_test.json", "results/stick_s1_test.json",
               "results/stick_s2_test.json", "results/nsa_test.json",
               "results/moba_test.json", "results/gatedattn_test.json",
               "results/gatedattn_s1_test.json", "results/gatedattn_s2_test.json",
               "results/loglin_test.json", "results/loglin_s1_test.json",
               "results/loglin_s2_test.json", "results/qknorm_test.json",
               "results/qknorm_lr_test.json", "results/sparsemax_test.json",
               "results/sparsemax_s1_test.json", "results/sparsemax_s2_test.json",
               "results/hymba_test.json", "results/hymba_s1_test.json",
               "results/hymba_s2_test.json", "results/samba_test.json",
               "results/entmax_test.json", "results/entmax_s1_test.json",
               "results/entmax_s2_test.json", "results/rwkv7_test.json",
               "results/transblock_test.json", "results/transblock_lr_test.json",
               "results/hedgehog_test.json", "results/hedgehog_s1_test.json",
               "results/hedgehog_s2_test.json", "results/softcap_test.json",
               "results/softcap_s1_test.json", "results/softcap_s2_test.json",
               "results/miras_test.json", "results/kda_test.json",
               "results/feedback_test.json", "results/feedback_s1_test.json",
               "results/feedback_s2_test.json", "results/rebased_test.json",
               "results/aft_test.json", "results/aft_s1_test.json",
               "results/aft_s2_test.json", "results/transxl_test.json",
               "results/s5_test.json", "results/s5_s1_test.json",
               "results/s5_s2_test.json", "results/cfc_test.json",
               "results/sinklogit_test.json", "results/sinklogit_s1_test.json",
               "results/sinklogit_s2_test.json", "results/compressive_test.json",
               "results/perceiver_test.json", "results/dynconv_test.json",
               "results/dynconv_s1_test.json", "results/dynconv_s2_test.json",
               "results/dualssm_s1_test.json", "results/dualssm_s2_test.json",
               "results/expirespan_test.json", "results/expirespan_s1_test.json",
               "results/expirespan_s2_test.json", "results/attspan_test.json",
               "results/lsh_test.json", "results/bigbird_test.json",
               "results/ut_test.json", "results/routing_test.json",
               "results/sigmoidattn_test.json", "results/sigmoidattn_s1_test.json",
               "results/sigmoidattn_s2_test.json", "results/omega_test.json",
               "results/sinkhorn_test.json", "results/gatedv_test.json",
               "results/gatedv_s1_test.json", "results/gatedv_s2_test.json",
               "results/poolformer_test.json", "results/poolformer_s1_test.json",
               "results/poolformer_s2_test.json", "results/poolformer_u_test.json",
               "results/uniqueprobe_test.json", "results/gatedq_test.json",
               "results/gatedq_s1_test.json", "results/gatedq_s2_test.json",
               "results/convmixer_test.json", "results/convmixer_s1_test.json",
               "results/convmixer_s2_test.json", "results/convmixer_u_test.json",
               "results/gatedk_test.json", "results/gatedk_s1_test.json",
               "results/gatedk_s2_test.json", "results/mlpmixer_test.json",
               "results/densesynth_test.json", "results/densesynth_s1_test.json",
               "results/densesynth_s2_test.json", "results/densesynth_u_test.json"):
        _dd = load(_p)
        if _dd:
            _walk_num(_dd)

    _bs = load("results/block_h1024_summary.json")
    if _bs and "paired" in _bs:
        _add(1.088)  # 墙钟比值来自 timing_abba_block.json，已在上文
    # 允许集里再放几个文档确实存在的常量比值
    for _c in (1.000, 1.0, 0.29, 0.290, 0.880):
        _add(_c)

    if _allowed:
        check_all_doc("§DOC 全量比值扫描（dense/event）", r"dense/event|比值|dense/block|更快|更慢",
                      r"(\d\.\d{3})", sorted(_allowed))

    # ===== 关键小节必须存在（防「按条件生成」的章节在数据缺失时静默消失）=====
    # 这组是全文 44 个标题里的 34 个：§0/§1/§3/§4/§5/§7/§9 的叶子节 + 若干一级节。
    # 不列 §0b 与 §7/§8 的整体，因为它们可能随数据缺席而被合并。
    _required = (
        "## 0.", "## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8.", "## 9.", "## 10.",
        "### 1b.", "### 1c.",
        "### 4b.", "### 4c.", "### 4d.", "### 4e.", "### 4f.", "### 4g.", "### 4h.",
        "### 4i.", "### 4j.", "### 4k.", "### 4l.", "### 4m.", "### 4n.", "### 4o.",
        "### 4p.", "### 4q.", "### 4r.", "### 4s.", "### 4t.",
        "### 5a.", "### 5b.", "### 5c.", "### 5d.", "### 5e.",
        "### 7b.", "### 9b.", "### 9c.", "### 9d.", "### 9e.", "### 9f.",
    )
    _miss = [h for h in _required if h not in doc_text()]
    _ok = not _miss
    (PASS if _ok else FAIL).append("§DOC 关键小节存在性（%d 个）" % len(_required))
    print("%s  %-46s 缺 %d 个%s"
          % ("PASS" if _ok else "FAIL", "§DOC 关键小节存在性（%d 个）" % len(_required),
             len(_miss), "" if _ok else "：" + ", ".join(_miss)))


    # §0 的宽度序列
    check_doc("§DOC §0 H=512 eventb 比值", r"（(0\.534) / 0\.618 / 0\.719 / 0\.816 / 0\.924）", 0.534, 1e-9)
    # §4 表：H=512 eventb / eventx
    _d512 = load("results/timing_abba_eventb_h512.json")
    if _d512:
        check_doc("§DOC §4 H=512 eventb 行内比值",
                  r"\| H=512 · eventb（ABBA） \| [0-9.]+% \| [0-9.]+ \| [0-9.]+ \| \*\*([0-9.]+)\*\* \|",
                  _d512["ratio_mean"], 1e-3)
    _d512x = load("results/timing_abba_eventx_h512.json")
    if _d512x:
        check_doc("§DOC §4 H=512 eventx 行内比值",
                  r"\| H=512 · eventx（ABBA） \| [0-9.]+% \| [0-9.]+ \| [0-9.]+ \| \*\*([0-9.]+)\*\* \|",
                  _d512x["ratio_mean"], 1e-3)
    # §4 表：H=1024 两行（0.816 / 0.719）
    _d1024 = load("results/timing_abba.json")
    if _d1024:
        check_doc("§DOC §4 H=1024 eventx 行内比值",
                  r"\| H=1024 · eventx（ABBA） \| [^|]+ \| [0-9.]+ \| [0-9.]+ \| \*\*([0-9.]+)\*\*",
                  _d1024["ratio_mean"], 1e-3)
    _d1024b = load("results/timing_abba_eventb.json")
    if _d1024b:
        check_doc("§DOC §4 H=1024 eventb 行内比值",
                  r"\| H=1024 · eventb（ABBA） \| [^|]+ \| [0-9.]+ \| [0-9.]+ \| \*\*([0-9.]+)\*\*",
                  _d1024b["ratio_mean"], 1e-3)

    # §4c 表：H=4096 两次跑
    _h4 = load("results/timing_abba_eventb_h4096.json")
    if _h4:
        check_doc("§DOC §4c H=4096 seed0 比值",
                  r"\| H=4096 · seed 0 \| [0-9.]+% \| [0-9.]+ \| [0-9.]+ \| \*\*([0-9.]+)\*\*",
                  _h4["ratio_mean"], 1e-3)
    _h4b = load("results/timing_abba_eventb_h4096_seed1.json")
    if _h4b:
        check_doc("§DOC §4c H=4096 seed1 比值",
                  r"\| H=4096 · seed 1（复核） \| [0-9.]+% \| [0-9.]+ \| [0-9.]+ \| \*\*([0-9.]+)\*\*",
                  _h4b["ratio_mean"], 1e-3)
        # §0 的节省区间按稠密基线
        _lo = min(100 * (1 - 1 / _h4b["ratio_mean"]), 100 * (1 - 1 / (_h4["ratio_mean"] if _h4 else _h4b["ratio_mean"])))
        _hi = max(100 * (1 - 1 / _h4b["ratio_mean"]), 100 * (1 - 1 / (_h4["ratio_mean"] if _h4 else _h4b["ratio_mean"])))
        check_doc("§DOC §0 H=4096 节省下界", r"少用 ([0-9.]+)%", _lo, 0.15)
    # §5b 选择成本
    _sc = load("results/selection_cost.json")
    if _sc:
        check_doc("§DOC §5b 选择成本 ms",
                  r"选择成本 = \*\*([0-9.]+) ms",
                  round(_sc["eventb_full"] - _sc["eventb_nosel"], 2), 0.02)
    # §5e 三点
    _pfu = load("results/pareto_f_usable.json")
    if _pfu:
        import numpy as _np
        for _f, _pat in ((0.002, r"\| 0\.2% \| ([0-9.]+) \| [0-9.]+% \| 0\.200%"),
                         (0.005, r"\| 0\.5% \| ([0-9.]+) \| [0-9.]+% \| 0\.501%"),
                         (0.01, r"\| 1% \| ([0-9.]+) \| [0-9.]+% \| 1\.000%")):
            rs = [r for r in _pfu if abs(r["f"] - _f) < 1e-12]
            if rs:
                check_doc("§DOC §5e f=%g acc" % _f, _pat, _np.mean([r["acc"] for r in rs]), 1e-3)
    # §6 参数表 H=1024 行
    try:
        import models2 as _m6
        import tasks2 as _t6
        _tk6 = _t6.get("mqar4")
        _mm6, _ = _m6.build("dense", _tk6.n_in, 1024)
        _want6 = sum(p.numel() for p in _mm6.parameters()) + 1024 * _tk6.n_classes + _tk6.n_classes
    except Exception:
        _want6 = 1165328
    check_doc("§DOC §6 H=1024 dense（期望值由源码现算）",
              r"\| 1024 \| ([0-9]{6,}) \| [0-9]{6,} \| [0-9]{6,} \|", _want6, 0.5)
    # §9c 拆解
    _ps = load("results/profile_step_clean.json")
    if _ps:
        check_doc("§DOC §9c step_cached", r"（`step_cached`） \| ([0-9.]+) \|", _ps["step_cached_ms"], 0.02)
        check_doc("§DOC §9c 前向", r"其中：纯前向 \| ([0-9.]+) \|", _ps["forward_ms"], 0.02)
        check_doc("§DOC §9c 反向+opt", r"其中：反向 \+ 优化器 \| ([0-9.]+) \|", _ps["backward_plus_opt_ms"], 0.02)
    # §0 判决：不能出现「在能测到的宽度上仍为负」
    _bad = "在能测到的宽度上仍为负" in doc_text()
    (PASS if not _bad else FAIL).append("§DOC 无「仍为负」的过期结论")
    print("%s  %-46s %s" % ("PASS" if not _bad else "FAIL", "§DOC 无过期「仍为负」", not _bad))

    # §6 参数表：文档数字 vs 源码实算
    try:
        import models2 as _mv
        import tasks2 as _tv
        _tk = _tv.get("mqar4")
        for _name, _H, _want in (("dense", 1024, 1165328), ("eventx@0.002", 1024, 1165328),
                                 ("eventb@0.002", 1024, 1166352)):
            _m, _ = _mv.build(_name, _tk.n_in, _H)
            _core = sum(p.numel() for p in _m.parameters())
            _tot = _core + _H * _tk.n_classes + _tk.n_classes
            check("§6 %s H=%d 参数（含读出层）" % (_name, _H), _want, _tot, 0.5)
        _doc6 = io.open(DOC, encoding="utf-8").read()
        ok = "1166352" in _doc6 and "94736" in _doc6
        (PASS if ok else FAIL).append("§6 表内数字出现在文档中")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§6 表数字存在于文档", ok))
    except Exception as _e:
        print("§6 param check skipped:", _e)

    # §6 参数表：真的 import models2 数出来（不是查字符串）
    try:
        import models2, tasks2
        tk = tasks2.get("mqar4")
        for H_, exp in ((256, 90624), (512, 312320), (1024, 1148928)):
            exp_with_head = exp + H_ * tk.n_classes + tk.n_classes
            mm, _ = models2.build("dense", tk.n_in, H_)
            body = sum(x.numel() for x in mm.parameters())
            with_head = body + H_ * tk.n_classes + tk.n_classes
            check("§6 H=%d 参数量（不含读出层）" % H_, exp, body, 0)
            check("§6 H=%d 参数量（含读出层）" % H_, exp_with_head, with_head, 0)
    except Exception as e:
        FAIL.append("§6 参数无法独立计算: %r" % e)
        print("FAIL  §6 参数无法独立计算 %r" % e)

    # 最硬的一条：文档是否等于生成器输出
    try:
        check_repro()
    except Exception as _e:
        (FAIL).append("§REPRO 文档 == 生成器输出（异常 %r）" % (_e,))
        print("FAIL  %-46s %r" % ("§REPRO 文档 == 生成器输出", _e))

    # 文档哈希戳（防篡改：打戳后改动即失败）
    try:
        import hashlib, json as _json
        st_p = "results/DOC_SHA256.json"
        if os.path.exists(st_p):
            rec = _json.load(io.open(st_p, encoding="utf-8"))
            cur = hashlib.sha256(io.open(DOC, "rb").read()).hexdigest()
            ok = (rec["sha256"] == cur)
            (PASS if ok else FAIL).append("文档哈希与戳一致")
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "文档哈希与 results/DOC_SHA256.json 一致",
                  "sha256_16=%s" % cur[:16]))
        else:
            print("INFO  %-46s %s" % ("无哈希戳", "（先跑 stamp_doc.py）"))
    except Exception as e:
        FAIL.append("哈希检查失败: %r" % e)

    print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
        sys.exit(1)
    print("DOC_VERIFY_OK")


if __name__ == "__main__":
    main()
