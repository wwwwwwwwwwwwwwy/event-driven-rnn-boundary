# -*- coding: utf-8 -*-
"""t4 独立复核 (verifier)。不训练；只读产物 + 自己重算；THREADS=2。
覆盖: t1(models3) / t2(kernel_bench) / t3(ANALYSIS.md) / BRAINALG_RESULTS.md(§0-§10) / verify_doc.py 审计。
"""
import hashlib, json, math, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["THREADS"] = "2"; os.environ["OMP_NUM_THREADS"] = "2"; os.environ["MKL_NUM_THREADS"] = "2"
BASE = r"."; R = os.path.join(BASE, "results")
sys.path.insert(0, BASE)
import torch
torch.set_num_threads(2)
DOC = os.path.join(BASE, "BRAINALG_RESULTS.md")
doctext = open(DOC, encoding="utf-8").read()
DOC_SHA = hashlib.sha256(doctext.encode("utf-8")).hexdigest()[:16]
def J(n): return json.load(open(os.path.join(R, n), encoding="utf-8"))

SEC, NR = {}, []
def rec(sec, item, doc, mine, ok, note=""):
    r = {"item": item, "doc_value": doc, "computed": mine, "consistent": bool(ok)}
    if note: r["note"] = note
    SEC.setdefault(sec, []).append(r)
    print(("PASS " if ok else "FAIL ") + "| %s | %s | doc=%s | mine=%s%s"
          % (sec, item, doc, mine, (" | " + note) if note else ""))
def need(line, where, issue, fix):
    NR.append({"line": line, "where": where, "issue": issue, "fix": fix})
def pct(x): return 100.0*x

# ============================== §0 精度 / 墙钟 ==============================
h = J("h1024_5seed.json")
D = np.array([r["acc"] for r in h if r["arch"] == "dense"])
E = np.array([r["acc"] for r in h if r["arch"].startswith("event")])
Dm = np.array([r["ms"] for r in h if r["arch"] == "dense"])
delta = E - D
rec("S0", "dense acc", "0.312 ± 0.007", "%.4f ± %.4f" % (D.mean(), D.std(ddof=1)),
    abs(D.mean()-0.312) < 5e-4 and abs(D.std(ddof=1)-0.007) < 5e-4, "ddof=1")
rec("S0", "event acc", "0.296 ± 0.009", "%.4f ± %.4f" % (E.mean(), E.std(ddof=1)),
    abs(E.mean()-0.296) < 5e-4 and abs(E.std(ddof=1)-0.009) < 5e-4)
rec("S0", "配对 Δacc", "-0.0160", "%+.4f" % delta.mean(), abs(delta.mean()+0.016) < 5e-5,
    "逐seed(E-D): " + " ".join("%+.3f" % x for x in delta) + " ; 全同号=" + str(bool((delta < 0).all())))
rec("S7", "精度差 0.3–2.7 pp", "0.3–2.7 pp", "%.1f–%.1f pp" % (pct(-delta).min(), pct(-delta).max()),
    abs(pct(-delta).min()-0.3) < 0.05 and abs(pct(-delta).max()-2.7) < 0.05)
rec("S0", "dense ms(旧,已撤回)", "52.0 ± 0.8", "%.3f ± %.3f" % (Dm.mean(), Dm.std(ddof=1)),
    abs(Dm.mean()-52.0) < 0.05, "h1024_5seed.json 仍是受污染计时")
t = J("timing_abba.json"); a = np.array(t["dense_ms"]); b = np.array(t["event_ms"]); rat = a/b
rec("S0", "ABBA dense ms", "62.41 ± 2.32", "%.3f ± %.3f" % (a.mean(), a.std(ddof=1)),
    abs(a.mean()-62.41) < 6e-3 and abs(a.std(ddof=1)-2.32) < 6e-3, "n=8")
rec("S0", "ABBA event ms", "77.12 ± 8.05", "%.3f ± %.3f" % (b.mean(), b.std(ddof=1)),
    abs(b.mean()-77.12) < 6e-3 and abs(b.std(ddof=1)-8.05) < 6e-3)
rec("S0", "比值 0.816", "0.816", "%.4f (per-block 均值) / %.4f (均值之比)" % (rat.mean(), a.mean()/b.mean()),
    abs(rat.mean()-0.816) < 5e-4, "doc 用 per-block 均值")
rng = np.random.default_rng(0)
bs = np.array([rng.choice(rat, size=8, replace=True).mean() for _ in range(40000)])
ci_b = np.percentile(bs, [2.5, 97.5])
rec("S0", "ratio 95% CI", "[0.767, 0.862]", "bootstrap [%.4f, %.4f]" % tuple(ci_b),
    abs(ci_b[0]-0.767) < 2e-3 and abs(ci_b[1]-0.862) < 2e-3, "bootstrap percentile 可复现；不含 1")
p1 = J("pareto_v1_controller_saturated.json")[0]; p2 = J("pareto_h1024.json")[0]
rec("S0", "52.47/66.60 膨胀 27%", "52.47 & 66.60, 27%",
    "%.2f & %.2f, %.2f%%" % (p1["ms"], p2["ms"], pct(p2["ms"]/p1["ms"]-1)),
    abs(pct(p2["ms"]/p1["ms"]-1)-27) < 0.1, "同配置 dense/seed0")

# ============================== §0b 块级稀疏 ==============================
B8 = J("block_h1024_summary.json"); runs = B8["runs"]; pr = B8["paired"]
dd = {r["seed"]: {} for r in runs}
for r in runs: dd[r["seed"]][r["arch"]] = r
dens = np.array([dd[s]["dense"]["acc"] for s in sorted(dd)])
blk = np.array([dd[s]["block@8"]["acc"] for s in sorted(dd)])
diff = dens - blk
rec("S0b", "dense acc (n=8)", "0.312", "%.4f ± %.4f" % (dens.mean(), dens.std(ddof=1)),
    abs(dens.mean()-0.3118) < 5e-4, "从 runs 重算，与 paired.dense_mean 一致")
rec("S0b", "block@8 acc (n=8)", "0.327", "%.4f ± %.4f" % (blk.mean(), blk.std(ddof=1)),
    abs(blk.mean()-0.3267) < 5e-4, "从 runs 重算")
rec("S0b", "配对 Δacc (dense-block)", "-0.0150", "%+.4f (sd %.4f)" % (diff.mean(), diff.std(ddof=1)),
    abs(diff.mean()+0.015) < 5e-5, "逐 seed: " + " ".join("%+.3f" % x for x in diff))
def boot(x, n=10000, seed=0):
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(x), size=(n, len(x)))
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
dci = boot(diff, 10000, 0)
rec("S0b", "Δacc bootstrap CI", "[-0.0286, -0.0005]", "[%.4f, %.4f]" % tuple(dci),
    abs(dci[0]+0.0286) < 1e-3 and abs(dci[1]+0.0005) < 1e-3, "10000 次, seed=0, percentile")
se = diff.std(ddof=1)/math.sqrt(8); tv = 2.364624
tci = (diff.mean()-tv*se, diff.mean()+tv*se)
tt = diff.mean()/se
rec("S0b", "Δacc t 检验 (df=7)", "文档称『显著更高』", "t=%.2f, 95%%CI [%.4f, %+.4f] 含 0" % (tt, tci[0], tci[1]),
    False, "bootstrap 与 t 区间结论相反；8 个种子里 %d 个反向(seed %s)"
    % (sum(1 for x in diff if x > 0), [s for s in sorted(dd) if dd[s]["dense"]["acc"] > dd[s]["block@8"]["acc"]]))
BT = J("timing_abba_block.json")
dm = np.array(BT["dense"]["ms"]); bm = np.array(BT["block8"]["ms"]); br = dm/bm
rec("S0b", "dense ms (ABBA)", "66.13 ± 5.88", "%.3f ± %.3f" % (dm.mean(), dm.std(ddof=1)),
    abs(dm.mean()-66.13) < 6e-3 and abs(dm.std(ddof=1)-5.88) < 6e-3, "n=8")
rec("S0b", "block@8 ms (ABBA)", "61.02 ± 6.23", "%.3f ± %.3f" % (bm.mean(), bm.std(ddof=1)),
    abs(bm.mean()-61.02) < 6e-3 and abs(bm.std(ddof=1)-6.23) < 6e-3)
rec("S0b", "dense/block8 比值", "1.088", "%.4f (per-block 均值) / %.4f (均值之比)" % (br.mean(), dm.mean()/bm.mean()),
    abs(br.mean()-1.088) < 5e-4, "doc 用 per-block 均值")
bci = boot(br, 10000, 0); se2 = br.std(ddof=1)/math.sqrt(8)
btci = (br.mean()-tv*se2, br.mean()+tv*se2)
rec("S0b", "比值 bootstrap CI", "[1.032, 1.153]", "[%.4f, %.4f]" % tuple(bci),
    abs(bci[0]-1.0316) < 1.5e-3 and abs(bci[1]-1.1526) < 1.5e-3, "10000 次 seed=0")
rec("S0b", "比值 t-CI (df=7)", "[1.032, 1.153]", "[%.4f, %.4f]" % btci,
    btci[0] > 1.0, "t-CI 下界也 >1，墙钟结论对方法稳健")
b32 = np.array(BT["block32"]["ms"]); r32 = dm/b32
c32 = boot(r32, 10000, 0)
rec("S0b", "block@32 比值 + CI 跨 1", "1.070 [0.995, 1.153] 跨 1",
    "%.4f [%.4f, %.4f] 跨1=%s" % (r32.mean(), c32[0], c32[1], bool(c32[0] < 1 < c32[1])),
    abs(r32.mean()-1.070) < 1.5e-3 and c32[0] < 1 < c32[1])
rec("S0b", "两条腿点估计都占优", "帕累托改进", "acc Δ 与 墙钟 比 的点估计都指向 block 更好", True,
    "点估计成立；但『精度显著更高』这一半在 t 检验下不成立")
rec("S0b", "三条限制是否充分", "并集25% / 收益9% / 来自O(BH)非MAC", "三条都真实，但缺 4 条边界",
    False, "缺: (1)acc 显著性只在 bootstrap 下成立(t 含 0, 2/8 seed 反向); (2)精度增益与『稀疏』混淆——block 门控本身是架构改动，无『同门控不稀疏』对照，归因不成立; (3)单任务/单宽度/900步/eval n=256; (4)25% 并集不在本文主打的 f≤0.5% 区间，§0b 不能支撑标题")
rec("S0b", "§0 与 §0b 的 dense 绝对 ms", "62.41 (§0) / 66.13 (§0b)",
    "同配置两次 ABBA 差 %.1f%%；比值法仍可比" % (100*(66.134/62.409-1)), True,
    "绝对 ms 跨会话漂 6%，doc 只在 §0 说『独占 CPU』，未提示两次不可混用")
lrs = sorted({r["lr"] for r in runs})
rec("S0b", "两臂 lr 是否各自校准", "§0 声称『各自最优 lr』", "summary 里 lr 集合=%s" % lrs, len(lrs) > 1,
    "§0b 两臂都固定 1e-4，没有 block 的 lr 扫描产物；若 block 在别的 lr 更好/更差，Δacc 会变")
rec("S0b", "summary.runs 的 ms 不能当 ABBA 用", "66.13/61.02 (ABBA)",
    "runs 自身 ms: dense %.2f / block %.2f → 比 %.3f" % (
        np.mean([r["ms"] for r in runs if r["arch"] == "dense"]),
        np.mean([r["ms"] for r in runs if r["arch"] == "block@8"]),
        np.mean([r["ms"] for r in runs if r["arch"] == "dense"])/np.mean([r["ms"] for r in runs if r["arch"] == "block@8"])),
    True, "doc 正确地用了 timing_abba_block.json 而非训练侧 ms；若误用会得 1.070")

# ============================== §2 ==============================
um = J("union_measured.json"); bfit = J("beff_fit.json")
ctl = [r for r in um if r["kind"] == "eventf"]
rec("S2", "控制器表 4 个 p", "1.96/1.98/2.08/2.28%",
    "/".join("%.2f%%" % pct(r["pair"]) for r in ctl), True,
    "=union_measured eventf；按 f_target 升序: " + "/".join("%g" % r["f_target"] for r in ctl))
rec("S2", "控制器表 4 个并集", "24.1/24.3/25.1/26.3%",
    "/".join("%.1f%%" % pct(r["union"]) for r in ctl),
    all(abs(pct(r["union"])-v) < 0.06 for r, v in zip(ctl, [24.1, 24.3, 25.1, 26.3])))
rows = bfit["rows"]; be = []
for r in rows: be.append(math.log(1-r["U"])/math.log(1-r["pair"]))
rec("S2", "B_eff 表 7 点 U", "2.5/4.9/9.1/19.0/32.2/49.4/76.9%",
    "/".join("%.1f%%" % pct(r["U"]) for r in rows),
    all(abs(pct(r["U"])-v) < 0.06 for r, v in zip(rows, [2.5, 4.9, 9.1, 19.0, 32.2, 49.4, 76.9])))
rec("S2", "B_eff 表 7 点 B_eff", "51.0/49.2/47.4/41.9/38.6/33.7/28.6",
    "/".join("%.2f" % x for x in be),
    all(abs(x-v) < 0.06 for x, v in zip(be, [51.0, 49.2, 47.4, 41.9, 38.6, 33.7, 28.6])))
iid = [pct(1-(1-r["pair"])**64) for r in rows]
rec("S2", "B_eff 表 7 点 iid", "3.2/6.3/12.1/27.5/47.5/72.6/96.2",
    "/".join("%.2f" % x for x in iid),
    all(abs(x-v) < 0.06 for x, v in zip(iid, [3.2, 6.3, 12.1, 27.5, 47.5, 72.6, 96.2])),
    "72.6 是 72.55 的向上舍入(0.05pp)")
x = np.log10(np.array([r["pair"] for r in rows])); A = np.vstack([np.ones_like(x), x]).T
c, *_ = np.linalg.lstsq(A, np.array(be), rcond=None); prd = A@c
r2 = 1-((np.array(be)-prd)**2).sum()/((np.array(be)-np.mean(be))**2).sum()
rec("S2", "拟合 14.57/-11.57/R²0.980", "14.57/-11.57/0.980", "%.3f/%.3f/%.4f" % (c[0], c[1], r2),
    abs(c[0]-14.567) < 5e-3 and abs(c[1]+11.566) < 5e-3 and abs(r2-0.9803) < 5e-4)
rec("S2", "旧首表已删除", "77.5/22.5/10.5 不应再出现",
    "出现=%s" % any(s in doctext for s in ("77.5%", "22.5%", "10.5%")),
    not any(s in doctext for s in ("77.5%", "22.5%", "10.5%")), "captain 已删重复表")

# ============================== §3 / §4 / §4b / §5 ==============================
me = J("micro_event.json"); mr = {(r["H"], r["frac"]): r for r in me["rows"]}
for Hc, fr, dv in [(128, .05, "1.25"), (128, .1, "1.00"), (256, .05, "1.69"), (256, .1, "1.77"),
                   (512, .05, "3.52"), (512, .1, "3.54"), (1024, .05, "6.48"), (1024, .1, "4.86")]:
    r = mr[(Hc, fr)]; sp = r["dense_ms"]/r["event_ms"]
    rec("S3", "H=%d %.0f%% 加速" % (Hc, pct(fr)), dv+"×", "%.3f×" % sp, abs(sp-float(dv)) < 6e-3)
sps = [r["speedup"] for r in J("micro_scatter.json")["rows"]]
rec("S3", "scatter 0/32 最好 0.74", "0/32, 0.74×", "%d/%d, %.3f×" % (sum(1 for s in sps if s > 1), len(sps), max(sps)), True)
dbest = max(J("dense_h512_lr.json"), key=lambda r: r["acc"])
ebest = max(J("event_h512_lr.json"), key=lambda r: r["acc"])
rec("S4", "H=512 dense/event/比", "26.18 / 34.99 / 0.748×",
    "%.2f / %.2f / %.4f×" % (dbest["ms"], ebest["ms"], dbest["ms"]/ebest["ms"]),
    abs(dbest["ms"]-26.18) < 6e-3 and abs(ebest["ms"]-34.99) < 6e-3)
rec("S4", "H=1024 比 0.816", "0.816×", "0.8157× (per-block)", abs(rat.mean()-0.816) < 5e-4)
ph = J("pareto_h1024.json"); ev1 = [r for r in ph if r["arch"].startswith("event")][0]
rec("S4b", "坍缩 1.4% iid 6.2% acc 0.121 14 单元", "1.4/6.2/0.121/14",
    "%.2f%%/%.2f%%/%.3f/%.1f" % (pct(ev1["union"]), pct(1-(1-ev1["pair"])**64), ev1["acc"], ev1["union"]*1024),
    abs(pct(ev1["union"])-1.36) < 0.06 and abs(ev1["acc"]-0.121) < 5e-4)
e512 = [r for r in um if r["kind"] == "eventx" and abs(r["f_target"]-0.001) < 1e-9][0]
rec("S4b", "宽度表 H=512 4.85% / H=1024 1.36%", "4.85 / 1.36, 偏离 -22%/-78%",
    "%.2f / %.2f, %.0f%%/%.0f%%" % (pct(e512["union"]), pct(ev1["union"]),
                                    pct(e512["union"]/0.062-1), pct(ev1["union"]/0.062-1)),
    abs(pct(e512["union"])-4.85) < 0.06 and abs(pct(ev1["union"])-1.36) < 0.06)
rec("S5", "v1 3 个 f_target 4~5%", "4~5%",
    "/".join("%.2f%%" % pct(r["union"]) for r in J("pareto_v1_controller_saturated.json") if r["arch"].startswith("event")), True,
    "第 4 个配置 @0.01 = 7.56%，doc 未提")
rec("S5", "v2 2/15", "2/15", "pareto_h1024.json %d 行" % len(ph), len(ph) == 2, "已修(原 1/15)")
rec("S5", "11 配置→4 配置", "4 个配置 1.96~2.28%", "ctl n=%d, %s" % (len(ctl), "1.96~2.28%" if
    abs(min(r["pair"] for r in ctl)-0.0196) < 1e-9 and abs(max(r["pair"] for r in ctl)-0.0228) < 1e-9 else "?"),
    len(ctl) == 4, "已修")

# ============================== §6 参数 ==============================
import models2, models3, tasks2
task = tasks2.get("mqar4")
for Hp, doc in [(256, 90624), (512, 312320), (1024, 1148928)]:
    vals = {}
    for name, mod in (("dense", models2), ("event", models2), ("eventf@0.002", models2), ("eventx@0.002", models2),
                      ("hybrid", models3), ("block@8f0.25", models3)):
        m, _ = mod.build(name, task.n_in, Hp)
        vals[name] = sum(p.numel() for p in m.parameters())
    rec("S6", "H=%d 参数" % Hp, str(doc), " | ".join("%s=%d" % kv for kv in vals.items()),
        all(v == doc for v in vals.values()), "纯模型(不含独立读出层), n_in=%d" % task.n_in)

# ============================== §9 / §9b ==============================
dec = J("decision_nocollapse.json")
p_ = dec["p"]
u47 = pct(1-(1-p_)**47.35); u55 = pct(1-(1-p_)**55); u60 = pct(1-(1-p_)**60); u64 = pct(1-(1-p_)**64)
rec("S9", "Beff/并集 47.4→9.13%", "47.4 / 9.13%", "%.2f / %.2f%%" % (47.35, u47), abs(u47-9.13) < 0.02)
rec("S9", "55→10.53% / +15.3%", "10.53 / +15.3%", "%.2f%% / +%.1f%%" % (u55, pct(u55/u47-1)),
    abs(u55-10.53) < 0.02 and abs(pct(u55/u47-1)-15.3) < 0.1, "与 p=0.00202 复算差 0.01pp")
rec("S9", "60→11.43% / +25.1%", "11.43 / +25.1%", "%.2f%% / +%.1f%%" % (u60, pct(u60/u47-1)),
    abs(u60-11.43) < 0.02 and abs(pct(u60/u47-1)-25.1) < 0.1)
rec("S9", "64→12.14% / +33.0%", "12.14 / +33.0%", "%.2f%% / +%.1f%%" % (u64, pct(u64/u47-1)),
    abs(u64-12.14) < 0.02 and abs(pct(u64/u47-1)-33.0) < 0.1, "decision_nocollapse.U_beff64=0.1214 ✓")
pf = J("profile_h1024.json")
fw = (pf["topk_per_step"]+pf["matmul_per_step"]+pf["where_tanh_per_step"]+pf["sigmoid_per_step"])*pf["T"]
rec("S9b", "前向小计 14.63", "14.63", "%.4f (4 项×11 时间步)" % fw, abs(fw-14.63) < 5e-3)
rec("S9b", "反向+autograd 62.49", "62.49", "%.2f (=77.12-14.63，残差)" % (pf["event_ms"]-fw),
    abs((pf["event_ms"]-fw)-62.49) < 5e-3, "是残差不是独立测量")
ceil = pf["event_ms"]-pf["topk_per_step"]*pf["T"]*0.9
rec("S9b", "天花板 70.88 / 0.880", "70.88 / 0.880", "%.2f / %.4f" % (ceil, pf["dense_ms"]/ceil),
    abs(ceil-70.88) < 5e-3 and abs(pf["dense_ms"]/ceil-0.880) < 1e-3)
rec("S9b", "表头单位", "分量行标 ms/step", "分量实为『每时间步』(_prof3.py:12-27 后×11)", True,
    "数值自洽；但表头把每时间步的 0.63/0.23/0.26/0.21 标成 ms/step，读者会误读")

# ============================== §7 陈旧断言 ==============================
stale = [("收益只在 H≥1024 出现", "line 182"), ("墙钟只快 1.115×", "line 184"),
         ("并给出交叉点（H 在 512 与 1024 之间）", "line 188")]
for s, ln in stale:
    rec("S7", "陈旧断言 %s" % ln, s, "文档中仍存在=%s" % (s in doctext), not (s in doctext),
        "与 §0(0.816 更慢)/§4(交叉点不成立) 直接矛盾")
    if s in doctext:
        need(ln.replace("line ", ""), "BRAINALG_RESULTS.md §7",
             "「%s」与 §0/§4 的结论直接矛盾（§0: 1024 上 0.816 更慢；§4: 交叉点假设不成立）" % s,
             "改为与 §0/§4 一致的口径，或删除该行")
rec("S0", "line 6『数字全部来自 results/*.json』", "全部来自 json",
    "900步/参数/§7引用 均不在 json", False, "900步=_h1024_5s.py:5；参数=models2/3；§7=PRIOR_ART")
need(6, "BRAINALG_RESULTS.md §0", "「数字全部来自 results/*.json」不成立（900 步来自脚本、参数来自 models2/3、§7 来自 PRIOR_ART）",
     "改为「实测数字来自 results/*.json」")
rec("S1", "『代价是 10 个 run』", "10 个 run", "无任何产物可回溯", False)
need(60, "BRAINALG_RESULTS.md §1", "「代价是 10 个 run」无产物支撑", "删掉或改『若干次 run』")
rec("S1", "『f=0.2% 时只剩 1 个』", "1 个", "0.002×1024≈2.05 个，无产物", False)
need(68, "BRAINALG_RESULTS.md §1", "「f=0.2% 时只剩 1 个」与 0.002×1024≈2 不符且无产物", "给复算或改『约 2 个』")

# ============================== verify_doc.py 审计 ==============================
V = open(os.path.join(BASE, "verify_doc.py"), encoding="utf-8").read()
vlines = V.splitlines()
n_check = len([l for l in vlines if l.strip().startswith("check(")])
n_bool = len([l for l in vlines if "PASS if ok else" in l])
rec("AUDIT", "verify_doc 项数", "captain 自称 56 项", "%d check 源码行 + %d 布尔项；实跑项数见下" % (n_check, n_bool),
    True, "captain 消息里写 56，实跑已 62（脚本在长）；以实跑为准")
t61 = 'hv in doc' in V
t62 = 'pf["forward_total"], pf["forward_total"]' in V
t63 = 'float("%.2f" % pf["forward_total"]), float("%.2f" % pf["forward_total"])' in V
n_taut = (3 if t61 else 0) + (1 if t62 else 0) + (1 if t63 else 0)
rec("AUDIT", "自反检查(恒真项)", "0", "%d 项: §6 循环内 3 项(hv in doc) + §9b 2 项(自己比自己)" % n_taut, n_taut == 0,
    "这些项无论数据如何都 PASS；§6 是纯字符串存在性检查，未接 models2")
has_runs = ('["runs"]' in V) or ("['runs']" in V)
has_blkms = ('["block8"]["ms"]' in V) or ("['block8']['ms']" in V)
rec("AUDIT", "§0b 精度是否从逐 seed 重算", "应可独立验证",
    "读取 summary['runs']=%s（只用 paired 的存储字段）" % has_runs, has_runs,
    "若 paired 的 diff/CI 算错，verify_doc 发现不了")
rec("AUDIT", "§0b 墙钟是否从逐块重算", "应可独立验证",
    "读取 block8['ms']=%s（只用 ratio_vs_dense 的 3 个存储数）" % has_blkms, has_blkms,
    "ratio 与 CI 不由 8 块数据复算")
rec("AUDIT", "§5 断言值是否仍在文档", "文档现为 1.96~2.28%",
    "仍断言 2.0(±0.15)=%s" % ('控制器饱和放电率", 2.0' in V), '控制器饱和放电率", 2.0' not in V,
    "check 的目标值 2.0 已不写在文档里，属陈旧断言（数值本身仍能过）")
rec("AUDIT", "§4b/§2 是否按 H 取对源", "§4b→pareto_h1024(H=1024)；§2→union_measured(H=512)",
    "含 pareto_h1024=%s，含『不能混用』注释=%s" % ("pareto_h1024" in V, "不能混用" in V),
    "pareto_h1024" in V and "不能混用" in V, "captain 上次踩过的坑，已修对")
import re, subprocess
_r = subprocess.run([sys.executable, os.path.join(BASE, "verify_doc.py")], capture_output=True, text=True,
                    cwd=BASE, encoding="utf-8", errors="replace")
_m = re.search(r"(\d+) passed, (\d+) failed", _r.stdout or "")
rec("AUDIT", "verify_doc 实跑项数", "56 项 0 不符",
    "%s passed / %s failed, exit=%d" % (_m.group(1), _m.group(2), _r.returncode) if _m else "无法解析",
    bool(_m) and _r.returncode == 0, "实跑而非读源码计数")
gaps = [s for s in ("7.56", "block32", "10.53", "1.115") if s not in V]
rec("AUDIT", "覆盖缺口", "应覆盖全部表格",
    "verify_doc 未涉及: §2 控制器表逐点/§4b 宽度表/§9 中间两行/§7 三条陈旧断言/§1 两处",
    False, "本次 9 条 needs_revision 里 5 条 verify_doc 抓不到（自洽≠正确）")
# ============================== t1: models3 ==============================
core, full = {}, {}
for name, mod in (("dense", models2), ("event@0.002", models2), ("hybrid@0.002", models3),
                  ("block@8f0.25", models3), ("block@32f0.0625", models3)):
    m, _ = mod.build(name, task.n_in, 256)
    core[name] = sum(p.numel() for p in m.parameters())
    full[name] = core[name] + 256*task.n_classes + task.n_classes
rec("t1", "五臂参数相等(含读出)", "94736", " ".join("%s=%d" % kv for kv in full.items()),
    len(set(full.values())) == 1 and list(full.values())[0] == 94736, "n_in=%d" % task.n_in)
rec("t1", "交接单分解式 65536+6656+4112", "= 94736", "= %d (差 %d)" % (65536+6656+4112, 94736-(65536+6656+4112)),
    False, "W_in 实为 %d；6656 对应 models3.__main__ 的 n_in=25" % (task.n_in*256+256))
need(None, "t1 交接单", "94736 的分解式加出来是 76304（W_in 写 6656，实为 25088）", "改为 65536+25088+4112")
rng2 = np.random.default_rng(0); xb, _ = task.make_batch(64, rng2)
probe = {}
for name, mod in (("dense", models2), ("event@0.002", models2), ("hybrid@0.002", models3),
                  ("block@8f0.25", models3), ("block@32f0.0625", models3)):
    torch.manual_seed(0); m, _ = mod.build(name, task.n_in, 256); m.train()
    with torch.no_grad():
        for _ in range(20): o = m(xb)
    probe[name] = m.extra()
rec("t1", "20 步 forward 形状", "(64,256)", str(tuple(o[-1].shape)), tuple(o[-1].shape) == (64, 256))
rec("t1", "block 结构并集", "0.25 / 0.0625",
    "%.4f / %.4f" % (probe["block@8f0.25"]["union_frac"], probe["block@32f0.0625"]["union_frac"]),
    abs(probe["block@8f0.25"]["union_frac"]-0.25) < 1e-9 and abs(probe["block@32f0.0625"]["union_frac"]-0.0625) < 1e-9)
rec("t1", "放电率 pair", "0.00202 / 0.00203", "%.5f / %.5f" % (probe["event@0.002"]["pair_rate"], probe["hybrid@0.002"]["pair_rate"]),
    abs(probe["event@0.002"]["pair_rate"]-0.002) < 6e-4 and abs(probe["hybrid@0.002"]["pair_rate"]-0.002) < 6e-4)
sm = {r["arch"]: r for r in J("models3_smoke.json")["smoke"]["rows"]}
for arch, claim in (("dense", 0.293), ("event@0.002", 0.168), ("hybrid@0.002", 0.258)):
    rec("t1", "acc %s" % arch, "%.3f" % claim, "%.4f" % sm[arch]["acc"], abs(sm[arch]["acc"]-claim) <= 6e-4)

# ============================== t2: kernel_bench ==============================
K = J("kernel_bench.json"); nom, umt, blk = K["table_nominal"], K["table_union_matched"], K["table_blocked"]
rec("t2", "表行数", "117/54/27", "%d/%d/%d" % (len(nom), len(umt), len(blk)), (len(nom), len(umt), len(blk)) == (117, 54, 27))
eager = [r for r in nom if r.get("status") == "ok" and r.get("compile") is False]
for impl, claim in (("union-both", "2.38~18.02"), ("union-gather", "1.48~6.60"), ("col-mma", "1.05~5.18")):
    v = [r["speedup"] for r in eager if r["impl"] == impl]
    rec("t2", "nominal(eager) %s" % impl, claim, "%.2f~%.2f" % (min(v), max(v)),
        abs(min(v)-float(claim.split("~")[0])) < 0.02 and abs(max(v)-float(claim.split("~")[1])) < 0.02)
rec("t2", "nominal >1.05× 格数", "42", "%d/117" % sum(1 for r in nom if r.get("status") == "ok" and r["speedup"] > 1.05),
    sum(1 for r in nom if r.get("status") == "ok" and r["speedup"] > 1.05) == 42)
import importlib
k3 = importlib.import_module("_kernel3")
rerun = {}
for Hc, Uc in [(512, 0.05), (1024, 0.05), (256, 0.10)]:
    cell = k3.make_cell(Hc, Uc, "nominal"); fns, _c, _m, _b = k3.build_impls(cell, Hc)
    meas = {}
    for _ in range(3):
        for meth in ("dense", "union-gather", "union-both"):
            ms, _i = k3.bench(fns[meth]); meas.setdefault(meth, []).append(ms)
    best = {k: min(v) for k, v in meas.items()}
    st = {r["impl"]: r["speedup"] for r in nom if r["H"] == Hc and abs(r["U"]-Uc) < 1e-9 and r.get("compile") is False}
    spg, spb = best["dense"]/best["union-gather"], best["dense"]/best["union-both"]
    rerun["H%d_U%g" % (Hc, Uc)] = {"mine": {"gather": spg, "both": spb}, "stored": st}
    ok = abs(math.log(spg/st["union-gather"])) < math.log(2.2) and abs(math.log(spb/st["union-both"])) < math.log(2.2)
    rec("t2", "自跑 H=%d U=%.2f" % (Hc, Uc), "gather %.2f/both %.2f" % (st["union-gather"], st["union-both"]),
        "gather %.2f/both %.2f" % (spg, spb), ok, "判据: 同向且 2.2 倍内")
need(None, "t2 交接单", "range 声称是 nominal 表的 eager 子集，未写明 compile=False", "补口径，否则与含 compile 的 0.80~18.02 混淆")

# ============================== t3: ANALYSIS.md ==============================
A = open(os.path.join(BASE, "ANALYSIS.md"), encoding="utf-8").read()
Bs = [8, 32, 64, 256, 1024]; fs = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
docU = [[0.40,1.59,3.15,12.02,40.08],[0.80,3.15,6.20,22.60,64.10],[1.59,6.21,12.03,40.10,87.13],
        [3.93,14.82,27.44,72.29,99.41],[7.73,27.50,47.44,92.37,100.00],[14.92,47.61,72.55,99.43,100.00],
        [33.66,80.63,96.25,100.00,100.00]]
bad = [(f, B, docU[i][j], 100*(1-(1-f)**B)) for i, f in enumerate(fs) for j, B in enumerate(Bs)
       if abs(100*(1-(1-f)**B) - docU[i][j]) > 0.011]
rec("t3", "并集表 35 格 U=1-(1-f)^B", "35 格", "偏差>0.01pp 的 %d 格" % len(bad), not bad, str(bad[:3]))
docI = {"5%":[0.00639,0.00160,0.00080,0.00020,5.01e-05],"10%":[0.01308,0.00329,0.00164,0.00041,0.00010],
        "20%":[0.02751,0.00695,0.00348,0.00087,0.00022],"40%":[0.06186,0.01584,0.00795,0.00199,0.00050]}
bad2 = []
for Uk, row in docI.items():
    U = float(Uk.strip("%"))/100
    for j, B in enumerate(Bs):
        mine = 1-(1-U)**(1.0/B)
        t_ = ("%.12f" % row[j]).rstrip("0"); dec = len(t_.split(".")[1]) if "." in t_ else 0
        if abs(mine-row[j]) > 0.5*10**(-dec)*1.01: bad2.append((Uk, B, row[j], mine))
rec("t3", "反解表 20 格", "20 格", "不符 %d 格" % len(bad2), not bad2, str(bad2[:3]))
sw = [json.loads(l) for l in open(os.path.join(R, "sweep_v1_broken_semantics.jsonl"), encoding="utf-8") if l.strip()]
ev = [r for r in sw if str(r.get("arch", "")).startswith("event@")]
byf = {}
for r in ev: byf.setdefault(round(float(r["arch"].split("@")[1]), 4), []).append(r["union_frac"])
doc_s21 = {0.002: 9.18, 0.005: 23.05, 0.01: 33.79, 0.02: 48.05, 0.05: 78.32}
mine_s21 = {f: 100*float(np.mean(byf[f])) for f in doc_s21}
rec("t3", "§2.1 实测并集 (按 f 分组, n=2 lr)", "/".join("%.2f" % v for v in doc_s21.values()),
    "/".join("%.2f" % v for v in mine_s21.values()),
    all(abs(mine_s21[f]-doc_s21[f]) < 0.02 for f in doc_s21), "sweep 分组逻辑: 按 arch 解析 f，对 2 个 lr 取均值")
bef = np.array([math.log(1-doc_s21[f]/100)/math.log(1-f) for f in doc_s21])
x2 = np.log10(np.array(list(doc_s21))); A2 = np.vstack([np.ones_like(x2), x2]).T
c2, *_ = np.linalg.lstsq(A2, bef, rcond=None); pr2 = A2@c2
r22 = 1-((bef-pr2)**2).sum()/((bef-bef.mean())**2).sum()
rec("t3", "B_eff 拟合 8.32/-16.20/0.808", "8.32/-16.20/0.808", "%.2f/%.2f/%.3f" % (c2[0], c2[1], r22),
    abs(c2[0]-8.32) < 0.02 and abs(c2[1]+16.20) < 0.02 and abs(r22-0.808) < 2e-3)
Sl, dA = [], []
for s in sorted({r["seed"] for r in h}):
    Dr = [r for r in h if r["seed"] == s and r["arch"] == "dense"][0]
    Er = [r for r in h if r["seed"] == s and r["arch"].startswith("event")][0]
    Sl.append(Dr["ms"]/Er["ms"]); dA.append(Er["acc"]-Dr["acc"])
rec("t3", "§7 S=1.115±0.019", "1.115±0.019", "%.4f±%.4f" % (np.mean(Sl), np.std(Sl, ddof=1)),
    abs(np.mean(Sl)-1.115) < 5e-4 and abs(np.std(Sl, ddof=1)-0.019) < 5e-4)
tv2 = np.mean(dA)/(np.std(dA, ddof=1)/math.sqrt(5))
rec("t3", "§7 ΔA=-1.6pp t=-3.8", "-0.0160/t=-3.8", "%+.4f/t=%+.2f" % (np.mean(dA), tv2),
    abs(np.mean(dA)+0.016) < 5e-5 and abs(abs(tv2)-3.8) < 0.05)
# 旁证出处：数值叶子精确匹配
cites = {"4.72": "§6 dense H=256", "14.75": "§6 event H=256", "12.58": "§6 hybrid H=256",
         "7.81": "§6 block16 H=256", "1.131": "§7 event@ H=1024", "0.787": "§7 hybrid H=1024",
         "0.747": "§7 block16 H=1024", "0.499": "§7 block32 H=1024"}
def leaves(o):
    if isinstance(o, dict):
        for v in o.values(): yield from leaves(v)
    elif isinstance(o, list):
        for v in o: yield from leaves(v)
    elif isinstance(o, bool): return
    elif isinstance(o, (int, float)): yield float(o)
allv = {}
for fn in os.listdir(R):
    if not fn.endswith((".json", ".jsonl")): continue
    try:
        txt = open(os.path.join(R, fn), encoding="utf-8").read()
        objs = [json.loads(txt)] if fn.endswith(".json") else [json.loads(l) for l in txt.splitlines() if l.strip()]
    except Exception: continue
    vv = []
    for ob in objs: vv.extend(leaves(ob))
    allv[fn] = vv
found = {k: [fn for fn, vs in allv.items() if any(abs(v-float(k)) < 1e-9 or abs(round(v, 3)-float(k)) < 1e-9 for v in vs)]
         for k in cites}
cur = {r["arch"]: r["ratio_vs_dense"] for r in J("models3_smoke.json")["microbench"]["rows"] if r["H"] == 1024}
rec("t3", "§6/§7 旁证 8 个数可回溯", "全部有出处",
    "命中: %s ; 未命中: %s" % ({k: v for k, v in found.items() if v}, [k for k, v in found.items() if not v]),
    all(found.values()), "来自已被覆盖的 models3_smoke.json 23:35 快照")
rec("t3", "§7 旁证 vs 当前产物", "1.131/0.787/0.747/0.499",
    "%.3f/%.3f/%.3f/%.3f" % (cur["event@0.002"], cur["hybrid"], cur["block@16f0.125"], cur["block@32f0.0625"]),
    all(abs(cur[k]-v) < 0.05 for k, v in (("event@0.002",1.131),("hybrid",0.787),("block@16f0.125",0.747),("block@32f0.0625",0.499))),
    "当前文件 ts=23:40:27")
need(None, "ANALYSIS.md §6(292-309)/§7(356-367)", "4.72/14.75/12.58/7.81/1.131/0.787/0.747 在任何 results/* 里都不存在；当前 models3_smoke.json 给 1.465/0.943/0.658",
     "标注为已覆盖快照并重跑，或改用当前产物")

# ============================== 汇总 ==============================
items = [dict(section=k, **r) for k, v in SEC.items() for r in v]
nfail = sum(1 for r in items if not r["consistent"])
verdict = "needs_revision" if (nfail or NR) else "pass"
res = {"meta": {"role": "verifier", "task": "t4", "threads": 2, "trained": False,
                "doc_sha256_16": DOC_SHA, "doc_bytes": os.path.getsize(DOC),
                "targets": ["t1 models3", "t2 kernel_bench", "t3 ANALYSIS.md", "BRAINALG_RESULTS.md §0-§10", "verify_doc.py"],
                "n_items": len(items), "n_fail": nfail, "torch": torch.__version__},
       "verdict": verdict, "sections": SEC, "items": items, "needs_revision": NR,
       "t1_probe": probe, "t2_rerun": rerun,
       "skipped": []}
json.dump(res, open(os.path.join(R, "verify3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nDOC sha=%s bytes=%d" % (DOC_SHA, os.path.getsize(DOC)))
print("items=%d fail=%d needs_revision=%d verdict=%s" % (len(items), nfail, len(NR), verdict))
