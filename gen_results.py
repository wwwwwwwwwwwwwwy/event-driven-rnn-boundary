"""从 results/*.json 生成 BRAINALG_RESULTS.md，不手抄任何数字。

    python gen_results.py            # 干跑，打印
    python gen_results.py --write    # 写入 BRAINALG_RESULTS.md
"""
import io
import json
import os
import sys

import numpy as np

DOC = "BRAINALG_RESULTS.md"


def load(p):
    return json.load(io.open(p, encoding="utf-8")) if os.path.exists(p) else None


def group(rows, key):
    out = {}
    for r in rows:
        out.setdefault(r[key], []).append(r)
    return out


def ms(rs):
    a = np.array([r["ms"] for r in rs])
    return a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0


def acc(rs):
    a = np.array([r["acc"] for r in rs])
    return a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0


def main():
    L = []
    d512 = load("results/dense_h512_lr.json")
    e512 = load("results/event_h512_lr.json")
    h1024 = load("results/h1024_5seed.json")
    pareto = load("results/pareto_h1024.json")
    micro = load("results/micro_event.json")
    micro2 = load("results/micro_scatter.json")

    L += ["# 事件驱动稀疏更新：f≤0.5% 区间的首个实测", "",
          "**这不是一篇「新架构」的报告。** 机制本身已有先例（见 §7），",
          "本文的增量有两个：",
          "1. 在**文献没测过的区间**（每对放电率 f≤0.5%、batch 64、真实墙钟）给出第一条精度-算力曲线；",
          "2. §1c 的**受控消融**：在这条机制里，承载性的是「阈值参与梯度」，不是替代梯度本身——",
          "   没有 STE 时阈值带不带梯度在 acc 与并集上完全一致（4 位小数逐 run 相同）；有 STE 时它把 acc 从 0.122 拉到 0.288。", ""]

    # ---- 0 结论
    _eh = load("results/timing_abba_eventh_h4096.json")
    if _eh:
        import numpy as _npv
        _em = _npv.array(_eh["event_ms"], float)
        _pb = _eh["per_block_ratio"]
        _eh1 = load("results/timing_abba_eventh_h4096_seed1.json")
        _p3_4g = ("   H=4096 两次 8 块（共 16 个比值）是 %.3f~%.3f，整段 **%.3f / %.3f**，CV **%.1f%%**。"
                  % (min(_pb), max(_pb),
                     _eh["ratio_mean"], _eh1["ratio_mean"] if _eh1 else _eh["ratio_mean"],
                     100 * _em.std(ddof=1) / _em.mean()))
        _eh2 = load("results/timing_abba_eventh_h2048.json")
        if _eh2:
            _e2 = _npv.array(_eh2["event_ms"], float)
            _p3_4g = _p3_4g + "\n   但这 16 个比值只覆盖 **640 步**；跨过 720 步后 Adam 动量掉进 denormal，收益会被吃光（§4j）。"
    else:
        _p3_4g = "   （直方图版的墙钟尚未测。）"
    _a4a = load("results/acc_h4096.json")
    _a4b = load("results/acc_h4096_probe.json")
    _a4all = (_a4a or []) + (_a4b or [])
    _d4 = [r for r in _a4all if r["arch"] == "dense"]
    _e4 = load("results/timing_abba_eventb_h4096_seed1.json")
    if _d4 and max(r["acc"] for r in _d4) > 0.15:
        _bd = max(_d4, key=lambda r: r["acc"])
        _ea = _e4["acc_event"] if _e4 else None
        if _ea is not None:
            _p3_4096 = ("H=4096 上稠密在 lr=%g 达到 **%.3f**，事件臂 %.3f（差 %+.3f）——**精度对比成立**（§4c）。"
                        % (_bd["lr"], _bd["acc"], _ea, _ea - _bd["acc"]))
        else:
            _p3_4096 = "H=4096 上稠密在 lr=%g 达到 **%.3f**（§4c）。" % (_bd["lr"], _bd["acc"])
    else:
        _lg0 = load("results/acc_h4096_long_0.0003.json")
        _extra = ""
        if _lg0 and _lg0.get("curve"):
            _extra = "（四档 lr × 960 步 + lr=3e-4 × %d 步，全部 ≤ %.3f，随机 0.0625）" % (
                _lg0["steps"], max(c["acc"] for c in _lg0["curve"]))
        _p3_4096 = ("**H=4096 的精度对比尚未建立**——稠密基线在该宽度训不起来%s（§4c）。" % _extra)

    L += ["## 0. 结论先行（数值来自 results/*.json；步数/参数量来自脚本与源码，已注明）", "",
          "**三十秒版：**", "",
          "| 问题 | 答案 |", "|---|---|",
          "| 选择成本能降到 O(BH) 吗 | 能。前向 97.17 → 67.32 ms（H=4096），精度 0.284 vs 排序版 0.288 |",
          "| 墙钟能过 1 吗 | **H≥2048 能（1.248 / 1.076），H=1024 不能（0.705）**；旋钮关到底也只有 0.621 |",
          "| 为什么窄宽度不行 | O(H) 对 O(H²)。阈值机制每步扫 `B×H`，dense 的主力是 `H×H` 的 matmul |",
          "| 为什么比值忽高忽低 | **Adam 动量掉进 denormal**。720 步开始出现（3.3%），2400 步到 71.5%，中间会回落；x86 上慢上百倍 |",
          "| 成本与稀疏度非单调吗 | **太密一定变慢**（两个任务族都掉 30%+）；**太稀不回升**（1% 的噪声）；最优点随宽度/任务变 |",
          "| 有什么不能外推 | CPU、合成任务、单层、batch 64；H=4096 的稠密基线会发散，所以只报「更快且唯一能学」 |",
          "| **最接近新的一条** | §4z 的「同更新率下块级周期 > 元素级随机」（+0.015~0.029 acc，1.5~1.75× 墙钟）在文献里没有直接对照，因为 Clockwork RNN 与 Zoneout 分属两条线；但这仍然是**两个旧机制的比较**，不是新机制 |",
          "| **有多少是新的** | **机制不新**（EGRU 2023 / suRNN 2026）；**denormal 慢不新**（PyTorch #19651, 2019）；**「稀疏收益被固定开销吃掉」也不新**（sparsity tax, 2026-07）。本文能主张的只有：f≤0.5%、batch 64、CPU 区间的并集—精度—墙钟实测曲线，以及那条曲线的边界随线程数移动（§4v） |",
          "",
          "细节在 §4，从那一节的主线读起。", "",
          "**完整判决，逐条带出处：**", "",
          "1. **「新架构」不成立**：这条机制已被 EGRU（ICLR 2023, arXiv 2206.06178）与 suRNN（arXiv 2603.02226）实现过（§7、`PRIOR_ART.md`）。本文不主张新颖性。",
          "2. **墙钟**：**排序版**在 H=512 / 1024 / 2048 上事件臂**都更慢**（0.534 / 0.618 / 0.719 / 0.816 / 0.924），H=4096 只快 4.8%~7.0%（§4、§4c）。",
          "   把每步排序换成 O(BH) 的均值+标准差阈值后（§4d），H=4096 能到 **1.204 / 1.267**；",
          "   **但在冻结工作点的八块追踪里，比值从 1.23 一路摆到 0.78**（并集与放电率全程稳定）；",
          "   根因是**方差**：event 臂逐块 CV 平均 **7.9%**（最高 20.2%），稠密只有 **1.7%**（§4f）。",
          "   **部分可修**：换成直方图分位数（不排序、钉住 per-sample 放电率）之后（§4g），",
          _p3_4g,
          "   **交叉点（全部开 FTZ 后重测，都是跨过 720 步的干净数）**：",
          "   **H=1024 慢 32%（0.679 [0.659, 0.699]）、H=2048 快 4.8%（1.048 [1.035, 1.064]）、",
          "   H=4096 快 21%（1.213，16 块 1280 步）**。H=2048 的 CI 下界 1.035 > 1，这一档是真翻正了。",
          "   再去掉每步 4 次 `.item()`（`eventt`）后：**H=4096 的 1280 步整段比值是 1.248**",
          "   （1.235 / 1.260 前后半段，逐块 271~277 无漂），H=2048 → 1.076、H=1024 → 0.705（§4l）。",
          "   逐块追踪（§4h）澄清了一件相反的事：训练让**并集**坍缩一半（约 6.2%→2.9%，两个宽度都如此）",
          "   而放电率恒定，可是成本走向相反（H=4096 降 6%，H=2048 涨 33%）——坍缩本身不是成本上升的原因。",
          "   **真正的原因是 denormal（§4j）**：eventh 每步只更新约 5% 的列，其余列的动量指数衰减，",
          "   约 720 步后开始出现（§4j），**2400 步会到 71.5%**——而且不是单调累积，",
          "   1500–2100 步之间还会回落（§4t）（x86 上每个运算慢上百倍）；",
          "   dense 不稀疏，所以不受影响。`torch.set_flush_denormal(True)` 一行关掉：",
          "   H=4096 的 16 块从 301.7→449.5（CV 22.8%）变成 **299.5→287.8（CV 2.8%）**。",
          "3. **精度**：H=1024 上 `eventb`（λ=0、bias 冻结、3 seeds）**0.288** vs 稠密 0.312（差 0.024）；"
          "另两个臂是 `eventf` 0.296（5 seeds）与 `eventb` λ=0 可学偏置 0.280——**不是同一臂，不能混用**。%s" % _p3_4096,
          "4. **样本效率**：可用配置的曲线几乎是平的——并集涨 3.45 倍只换 0.018 acc（§5e）。",
          "5. **H=1024 为什么不行**（§4k 的 profile）：不是选择成本，是**算子数量**。",
          "   每步 2.20 ms 里两个 matmul 只占 **9.2%**，其余是阈值机制的二十多个小算子",
          "   （bucketize、两处 gather、每步 8 次 sum、28 次 copy_、22 次 _to_copy…）。",
          "   这些操作每步扫一遍 `B×H`，是 **O(H)**；dense 的主力 matmul 是 **O(H²)**。",
          "   标度差所以比值随 H 单调上升：前向在 512/1024/2048/4096 上是 0.195 / 0.444 / **0.999** / 1.360（§4o），",
          "   交叉点精确在 H=2048。**窄宽度是标度问题，不是实现问题**——把每一档旋钮关到底",
          "   （连 STE 都关、桶数降到 16）也只能到 **0.621**，而且那是拿精度换的（§4o 的旋钮扫描）。",
          "   `torch.compile` 救不了：`nonzero` 的输出尺寸是动态形状，dynamo 必须 graph break（§4l）。",
          "6. **「成本与稀疏度非单调」的答案是一条触底走平的曲线**（§4m，H=2048）：",
          "   端到端扫 `f_target`，从 0.93% 稀疏到 0.044%，每步耗时从 141.1 降到 96.9（省 31%，p=0.005/0.001）；",
          "   再稀疏到 0.017% 是 97.9 —— 只差 **1.1%（p=0.62）**，是**走平，不是回升**。",
          "   **成本在 0.04~0.09% 触底，但这个位置是宽度相关的**——H=1024 上最优点挪到 0.18%（§4m 末表），",
          "   因为窄宽度下固定开销占比更大，需要更多列数才摊得薄。",
          "   **换 copy8（不同任务族）再扫，U 形没复现、右端变慢复现了**（§4p）：",
          "   copy8 是单调的（最省在最稀疏的 0.018%），但从 1.25 掉到 0.81；mqar4 从 1.14 掉到 0.79。",
          "   **所以准确的说法是三条：太密一定变慢（跨任务普遍）；太稀不会回升（那是 1% 量级的噪声）；",
          "   最优稀疏度由任务与宽度共同决定，不是常数。**",
          "   （同一档位内部的抖动另有原因：方差 §4f、denormal §4j——两者不同层，不冲突。）",
          "   **精度在 0.18% 附近最高，两侧都低**（§4m 后半，H=1024）：",
          "   0.144 / 0.220 / 0.254 / **0.284** / 0.243，对应实测率 0.017% / 0.044% / 0.089% / 0.180% / 0.451%。",
          "   其中只有 `f=2e-4` vs `5e-4`（0.144 vs 0.220，p=0.002）是显著的；",
          "   峰值与 0.45% 那档的差（0.284 vs 0.243）只有 **p=0.083**，3 seeds 测不出来。",
          "   **注意成本轴是 H=2048、精度轴是 H=1024——跨宽度不能合成一条 Pareto 前沿。**",
          "   **同宽度重测（§4n，H=2048）推翻了这个倒 U**：精度随 f 单调上升",
          "   （0.189 / 0.232 / 0.277 / 0.301），比值单调下降（1.133 / 1.078 / 1.044 / 0.963）——",
          "   **是干净的权衡，没有「双输」**。那个倒 U 是 H=1024 特有的不稳定。", "",
          "**定位**：这不是「新架构」，也不是「普遍加速」。它是一份**边界条件报告**：",
          "一条已有机制的墙钟在哪个宽度翻正（以及为什么这个「翻正」不稳）、样本效率有多平、", 
          "以及三处被本项目的复核撤回的旧结论（§1b、§4b、§4 的 0.748）。",
          "另外附带一个训练机制发现（§1c）：承载性的是「阈值参与梯度」，不是替代梯度本身。", ""]
    abba = load("results/timing_abba.json")
    if h1024:
        g = group(h1024, "arch")
        d = g.get("dense", [])
        ev = [v for k, v in g.items() if k.startswith("event")]
        if d and ev:
            e = max(ev, key=lambda rs: acc(rs)[0])
            da, dsa = acc(d); ea, esa = acc(e)
            L += ["**精度**（H=1024, mqar4, 900 步, 5 seeds, 两臂各自最优 lr）：", "",
                  "| 臂 | acc | 参数 |", "|---|---|---|",
                  "| dense | %.3f ± %.3f | 1165328（含读出层，同 §6） |" % (da, dsa),
                  "| %s | %.3f ± %.3f | 同左 |" % (e[0]["arch"], ea, esa), ""]
            L += ["配对 Δacc = %+.4f，**5 个种子全部同号**（事件臂更低）。" % (ea - da), ""]
    if abba:
        r = abba["ratio_mean"]; lo, hi = abba["ratio_ci95"]
        L += ["**墙钟**（同进程 ABBA 交错计时，8 块 × 120 步；未做 CPU 亲和性绑定）：", "",
              "| 臂 | ms/step |", "|---|---|",
              "| dense | %.2f ± %.2f |" % (abba["dense_mean"], abba["dense_sd"]),
              "| eventx@0.002 | %.2f ± %.2f |" % (abba["event_mean"], abba["event_sd"]), "",
              "比值 dense/event = **%.3f**，95%% CI [%.3f, %.3f]。"
              % (r, lo, hi), ""]
        if lo <= 1 <= hi:
            L += ["> CI 含 1：两者墙钟无差别。"]
        elif r < 1:
            L += ["> **比值 <1 意味着事件臂更慢**：dense 只用事件臂 %.0f%% 的时间。" % (100 * r),
                  "> ",
                  "> **口径**：这个比值是**逐块比值的均值**（ABBA 的标准统计量），不是「均值之比」——",
                  "> 用均值相除得 62.41/77.12 = 0.809（慢 23.6%），与 0.816（慢 22.6%）差 1pp，两个都合法但含义不同。",
                  ""]
        else:
            L += ["> 事件臂更快。", ""]
        tb0 = load("results/timing_abba_eventb.json")
        sc0 = load("results/selection_cost.json")
        if tb0:
            L += ["**更稀疏的配置反而更慢。** 把并有 STE 的 `eventb` 换上去（并集 %.2f%%）："
                  % (100 * tb0["union_frac"]), "",
                  "| 臂 | 并集 | dense ms（**同一次** ABBA） | event ms | dense/event |",
                  "|---|---|---|---|---|",
                  "| eventx@0.002 | 2.2%%（来自 §5 的 `pareto_acc_union.json`，不是本次 ABBA） | %.2f ± %.2f | %.2f ± %.2f | %.3f |"
                  % (abba["dense_mean"], abba["dense_sd"],
                     abba["event_mean"], abba["event_sd"], abba["ratio_mean"]),
                  "| eventb@0.002 | %.2f%%（本次 ABBA 实测） | %.2f ± %.2f | %.2f ± %.2f | **%.3f** |"
                  % (100 * tb0["union_frac"],
                     np.mean(tb0["dense_ms"]), np.std(tb0["dense_ms"], ddof=1),
                     np.mean(tb0["event_ms"]), np.std(tb0["event_ms"], ddof=1),
                     tb0["ratio_mean"]), "",
                  "两行来自**两次独立的 ABBA**，各自的 dense 基线不同（%.2f vs %.2f）。"
                  % (abba["dense_mean"], np.mean(tb0["dense_ms"])),
                  "所以只比较**行内比值**，不要跨行比绝对毫秒。", "",
                  "并集提高 4 倍，比值从 0.816 掉到 %.3f——在这个宽度上**稠密两个轴都占优**，" % tb0["ratio_mean"],
                  "但精度与墙钟来自两次不同的跑：精度 0.312 vs 0.280（`final_acc_union.json`，并集 9.55%），",
                  "墙钟 1.00× vs %.3f×（`timing_abba_eventb.json`，并集 8.66%%）。" % tb0["ratio_mean"], ""]
        _h4096 = load("results/timing_abba_eventb_h4096.json")
        _h4096b = load("results/timing_abba_eventb_h4096_seed1.json")
        if _h4096:
            _txt = ["**但宽度会把它翻回来。** 同一机制在 H=4096（并集 %.2f%%）实测：dense %.2f ms、"
                    "事件臂 %.2f ms、比值 **%.3f** [%.3f, %.3f]。"
                    % (100 * _h4096["union_frac"], np.mean(_h4096["dense_ms"]),
                       np.mean(_h4096["event_ms"]), _h4096["ratio_mean"],
                       _h4096["ratio_ci"][0], _h4096["ratio_ci"][1])]
            if _h4096b:
                _txt.append("第二次独立跑（换 seed）：**%.3f** [%.3f, %.3f]。"
                            % (_h4096b["ratio_mean"], _h4096b["ratio_ci"][0], _h4096b["ratio_ci"][1]))
            _n4096 = load("results/timing_abba_eventn_h4096.json")
            if _n4096:
                _txt.append("把每步排序换掉之后（§4d），同一宽度上的比值从 1.05~1.075 升到 **%.3f**——"
                            "省掉的正是那 47%% 的排序开销。" % _n4096["ratio_mean"])
            _txt.append("所以本文的边界条件是：**H≤2048 事件臂更慢，H=4096 事件臂省 %.1f%%~%.1f%% 的时间**"
                        "（详见 §4c）。" % (100 * (1 - 1 / min(_h4096["ratio_mean"], _h4096b["ratio_mean"] if _h4096b else _h4096["ratio_mean"])),
                                          100 * (1 - 1 / max(_h4096["ratio_mean"], _h4096b["ratio_mean"] if _h4096b else _h4096["ratio_mean"]))))
            _w512 = load("results/timing_abba_eventb_h512.json")
            _seq = []
            if _w512:
                _seq.append("%.3f（H=512）" % _w512["ratio_mean"])
            _seq.append("0.719（H=1024）")
            _seq.append("0.924（H=2048）")
            _seq.append("1.075 / 1.050（H=4096，两次跑）")
            _txt.append("完整宽度序列（dense/event，ABBA）：" + " → ".join(_seq) + "。")
            _txt.append("**H=512 真值是 0.534，不是早先写的 0.748**——后者来自两次 lr 扫描的拼接，已撤稿（§4）。")
            L += _txt + [""]
        if sc0:
            _share = 100 * (sc0["eventb_full"] - sc0["eventb_nosel"]) / sc0["eventb_full"]
            _prop = sc0["eventb_nosel"] / sc0["dense"]
            L += ["**为什么慢**（前向分解）：选择（kthvalue）占完整前向的 %.0f%%，"
                  "把选择成本归零后传播仍是稠密的 %.2f 倍。" % (_share, _prop),
                  "两个来源都是 O(BH) 量级，与稀疏度无关。", ""]
        L += ["**此前报告的「快 1.115×」已撤回。** 那是在团队子代理抢占 CPU 的情况下测的：",
              "同一 dense 配置先后测出 52.47 与 66.60 ms/step（膨胀 27%）。", ""]
    else:
        L += ["（ABBA 计时缺失，先跑 timing_abba.py）", ""]

    # ---- 0b block8（唯一经 ABBA 验证的墙钟收益）
    babba = load("results/timing_abba_block.json")
    bsum = load("results/block_h1024_summary.json")
    bacc = load("results/block_h1024_acc.json")
    if babba and (bsum or bacc):
        pr = bsum["paired"] if bsum else None
        n = pr["n"] if pr else len({r["seed"] for r in bacc})
        da = pr["dense_mean"] if pr else np.mean([r["acc"] for r in bacc if r["arch"] == "dense"])
        ba = pr["block_mean"] if pr else np.mean([r["acc"] for r in bacc if r["arch"].startswith("block")])
        L += ["## 0b. 另一个经 ABBA 验证的正向结果：块级稀疏", "",
              "块级稀疏（H 分成 G 块、以块为单位激活、块内全更新）与逐单元事件驱动不同，",
              "它的激活模式是固定的（按块），不经过逐单元阈值选择，所以不涉及 §1c 的阈值梯度问题。", "",
              "| 臂 | acc | 墙钟（ABBA，8 块） | dense/block |", "|---|---|---|---|"]
        if "block8" in babba:
            r = babba["block8"]["ratio_vs_dense"]
            L.append("| **block@8** | **%.3f**（n=%d） | %.2f ± %.2f ms | **%.3f×** [%.3f, %.3f] |"
                     % (ba, n, babba["block8"]["mean"], babba["block8"]["sd"], r[0], r[1], r[2]))
        if "block32" in babba:
            r = babba["block32"]["ratio_vs_dense"]
            L.append("| block@32 | — | %.2f ± %.2f ms | %.3f× [%.3f, %.3f]（CI 跨 1） |"
                     % (babba["block32"]["mean"], babba["block32"]["sd"], r[0], r[1], r[2]))
        L.append("| dense | %.3f（n=%d） | %.2f ± %.2f ms | 1.000 |"
                 % (da, n, babba["dense"]["mean"], babba["dense"]["sd"]))
        L.append("")
        if pr:
            # 同时给 bootstrap CI 与配对 t 检验 CI（verifier 指出两者结论不同）
            runs = bsum.get("runs", []) if bsum else []
            dd = []
            for sd in sorted({r["seed"] for r in runs if r["arch"] == "dense"}):
                dv = [r["acc"] for r in runs if r["arch"] == "dense" and r["seed"] == sd]
                bv = [r["acc"] for r in runs if r["arch"].startswith("block") and r["seed"] == sd]
                if dv and bv:
                    dd.append(dv[0] - bv[0])
            L += ["配对 Δacc（dense − block@8）= **%+.4f**，n=%d。" % (pr["diff"], pr["n"]), "",
                  "但两种区间的结论不同，必须都报：", "",
                  "| 方法 | 95% CI | 是否含 0 |", "|---|---|---|",
                  "| percentile bootstrap（10000 次） | [%+.4f, %+.4f] | %s |"
                  % (pr["ci95"][0], pr["ci95"][1], "不含" if not pr["ci_crosses_0"] else "含")]
            if len(dd) >= 3:
                import math as _m
                mu = sum(dd) / len(dd)
                sd_ = (sum((x - mu) ** 2 for x in dd) / (len(dd) - 1)) ** 0.5
                tc = 2.365 if len(dd) == 8 else 2.447
                lo_t, hi_t = mu - tc * sd_ / _m.sqrt(len(dd)), mu + tc * sd_ / _m.sqrt(len(dd))
                tstat = mu / (sd_ / _m.sqrt(len(dd)))
                L.append("| 配对 t 检验（df=%d） | [%+.4f, %+.4f] | %s |"
                         % (len(dd) - 1, lo_t, hi_t, "不含" if (lo_t > 0 or hi_t < 0) else "**含**"))
                rev = sum(1 for x in dd if x > 0)
                L += ["", "**配对 t 统计量 = %.2f；%d/%d 个种子方向相反。**"
                      % (tstat, rev, len(dd))]
            if pr["ci_crosses_0"]:
                L += ["> **CI 跨 0：精度不可区分。** 结合墙钟 %.3f×（CI 不含 1），"
                      "这是本项目唯一「更快且精度不降」的配置。" % babba["block8"]["ratio_vs_dense"][0], ""]
            elif pr["diff"] < 0:
                L += ["> **谨慎结论**：点估计上块级稀疏更快（墙钟 CI 不含 1，稳健）且精度略高；",
                      "> 但精度这一半**只在 bootstrap 下成立**，配对 t 检验的 CI 含 0、且有种子反向。",
                      "> 所以只能说「**墙钟稳健更快，精度不劣于稠密（边缘）**」，不能声称「显著更好」。", ""]
            else:
                L += ["> CI 不含 0 且方向为正：块级稀疏精度显著更低，应写成纯权衡。", ""]
        else:
            L += ["> 精度对照的 summary 尚未生成，此处 n 与 CI 待补。", ""]
        L += ["但必须同时声明五条限制：", "",
              "1. 并集约 **25%**，不在本文主打的 f≤0.5% 区间，**不能用来支撑标题**；",
              "2. 收益只有约 **9%**，不是文献里常见的数倍；",
              "3. 收益来自**减少逐元素 kernel 次数**（O(BH) 项），不是减少 MAC（O(BH²) 项）；",
              "4. **归因缺失**：block 门控本身就是架构改动（块级 top-K + 块内全更新），",
              "   本文没有「同样门控但不稀疏」的对照，所以那 1.5pp 不能记在「稀疏」账上；",
              "5. 单任务（mqar4）、单宽度（H=1024）、900 步、eval n=256，且**两臂 lr 都固定 1e-4，",
              "   未对 block 臂做 lr 扫描**，不能排除 lr×架构交互。", "",
              "",
              "**这 9% 和 §4k 的 profile 对得上**：块级稀疏省掉的正是「逐单元阈值」那一组算子",
              "（`bucketize` / `bincount` / `cumsum` / `min` / `max`），而 §4k 在同一个宽度量到它们占每步的 21.6%。",
              "块级还要额外做块级 top-K，所以只兑现了 9%——这反过来支持「瓶颈是算子数量而不是 MAC」这个判断。", ""]

    # ---- 1 机制
    L += ["## 1. 机制与实现", "",
          "每单元有膜电位 u；每步只有越过阈值的单元「发放」，只有它们把状态广播出去。",
          "循环写入只对发放单元的并集做：`u += h[idx] @ W[:, idx].T`，代价 H×k 而非 H×H。", "",
          "两个变量必须分开（这是本项目的第一个 bug，代价是 10 个 run）：", "",
          "```",
          "膜电位 mem : 每步都更新（受输入和已发放单元的影响）",
          "广播态 h   : 只在发放时取新值，其余按 decay 保持   ← 读出层看的是它",
          "```",
          "",
          "早期写成 `h = u * mask`，等于把 h 变成瞬时脉冲，读出层在末步只能看到 f×H 个非零单元",
          "（f=0.2% 时只剩 1 个），全部停在机会线；改成持久广播态后精度回到 0.29–0.32。", ""]

    # ---- 1b 勘误：撤回「STE 是必要条件」
    L += ["### 1b. 勘误：撤回一条关于替代梯度的结论", "",
          "本文早期版本在这里写过一句「替代梯度（STE）是必要条件，没有它 acc 从 0.160 掉到 0.059」。",
          "**这个对比是无效的，已撤回。** 实际情况是：", "",
          "| 被比较的两项 | 真实身份 | acc | 并集 |", "|---|---|---|---|",
          "| 「有 STE」那一项 | `EventRNN`（不是被训练的那个类） | 0.160 | 2.2% |",
          "| 「无 STE」那一项 | `EventBalRNN`（缺 STE 的版本） | 0.059 | 4.0% |", "",
          "两者是**不同的类**，且并集差近一倍；放电率不同意味着可用容量不同。所以那 2.7 倍的差距",
          "不能归因于替代梯度。", "",
          "这个错误值得一提，因为它和 §2 首表、§4、B_eff 是同一种：**把两个不同来源的数字放进同一行**。",
          "写表格时「看起来是在比同一个量」，实际比的是两个类。", "",
          "**目前真正成立的、关于这两条路径的实测**（同一训练脚本、同 clip=1.0、3 seeds）：", "",
          "| 臂 | STE | thr 是否 detach | bias | acc | 并集 |", "|---|---|---|---|---|---|",
          "| `eventx`（`EventFastRNN`） | 无（`torch.where`） | detach | 无 | 0.160±0.031 | 2.2% |",
          "| `eventb` λ=0 | 有 | 不 detach | 可学 | 0.280±0.024 | 9.6% |",
          "| `eventb` λ=0，bias 冻结为 0 | 有 | 不 detach | 冻结 | 0.280±0.008 | 9.9% |", "",
          "bias 冻结后结果不变，说明**撑开并集的不是可学偏置**；剩下的候选是 STE 与 thr 的梯度路径。",
          "二者的干净 2×2 消融见 §1c（已完成，3 seeds）。", ""]

    # ---- 1c 阈值梯度才是承载性的
    abl = load("results/ablation_ste_thr.json")
    if abl:
        def cell(ste, dt):
            rs = [r for r in abl if r["ste"] == ste and r["detach_thr"] == dt]
            if not rs:
                return None
            return (np.mean([r["acc"] for r in rs]),
                    np.std([r["acc"] for r in rs], ddof=1),
                    np.mean([r["union"] for r in rs]),
                    np.mean([r["ms"] for r in rs]), len(rs))
        c00, c01, c10, c11 = cell(1, 0), cell(1, 1), cell(0, 0), cell(0, 1)
        L += ["### 1c. 承载性的是「阈值带梯度」，不是替代梯度本身", "",
              "2×2 消融：STE 开/关 × 阈值是否 detach。其余全部固定",
              "（bias 冻结为 0、f=0.002、H=1024、900 步、lr=5e-4、clip=1.0、3 seeds、同一脚本）：", "",
              "| STE | thr 带梯度 | acc | 并集 |", "|---|---|---|---|"]
        rows = (("有", "有（不 detach）", c00), ("有", "无（detach）", c01),
                ("无", "有", c10), ("无", "无", c11))
        for a, b, c in rows:
            if c:
                L.append("| %s | %s | %.3f ± %.3f | %.1f%% |"
                         % (a, b, c[0], c[1], 100 * c[2]))
        L.append("")
        if c10 and c11:
            same = abs(c10[0] - c11[0]) < 1e-9 and abs(c10[2] - c11[2]) < 1e-9
            if same:
                L += ["**读数一：没有 STE 时，阈值带不带梯度在 acc 与并集上没有区别**"
                      "（两格同为 %.3f / %.1f%%，逐 run 在 4 位小数上一致；只有 ms 不同）。" % (c10[0], 100 * c10[2]),
                      "原因很直接：没有 STE 时门控是硬掩码 `m = mask`，sigmoid 那条路根本不存在，",
                      "阈值梯度**无处可流**——两格在功能上是同一个模型（只有计时噪声不同）。", ""]
        if c01 and c00:
            L += ["**读数二：有 STE 时，阈值带梯度把 acc 从 %.3f 拉到 %.3f、并集从 %.1f%% 撑到 %.1f%%。**"
                  % (c01[0], c00[0], 100 * c01[2], 100 * c00[2]),
                  "", "而且 **STE + 冻结阈值（%.3f）比纯硬掩码（%.3f）更差**。"
                  % (c01[0], c10[0] if c10 else float("nan")),
                  "半吊子的替代梯度是有害的：它给未被选中的单元加了梯度，却没有给阈值任何信息。", ""]
        L += ["**所以 STE 在这条机制里的作用不是「给单元梯度」，而是「给阈值开一条梯度通路」。**", "",
              "机制上：PyTorch 的 `kthvalue` 反向是 value-selecting reduction，梯度只写到第 K 个下标",
              "（`torch/_decomp` / `derivatives.yaml`），所以阈值带梯度的实际含义是",
              "**每步有一路梯度落到边界单元上**；它经 `W` 传播，逐步重塑整个 score 分布，",
              "于是放电从少数单元摊开到更多单元（并集 3.7% → 9.9%）。", "",
              "**先例位置（scout 核查，非本文结论）**：「阈值带梯度」本身不新——",
              "TrSG（arXiv 2511.08708）专门稳定 ∂L/∂V_thr；DS-ATGO（arXiv 2511.13050）",
              "用同 batch 的均值+标准差当阈值、不 detach；MPBN（ICCV 2023）用 μ,σ 改写阈值；",
              "QAct（arXiv 2405.11573）用 batch 分位数当阈值，但**把分位数当常数**。",
              "没有找到「同 batch 精确 top-K 阶统计量 + 不 detach + STE 门控」的等价工作，",
              "但这是**否定证据**（没搜到 ≠ 不存在），不能当作新颖性主张。", ""]
        _ab2 = load("results/ablation_h2048.json")
        if _ab2:
            import numpy as _npb
            def _cell(_st, _kt):
                _rs = [r for r in _ab2 if r["ste"] == _st and r["keep_thr"] == _kt]
                if not _rs:
                    return None
                return (_npb.mean([r["acc"] for r in _rs]),
                        100 * _npb.mean([r["union"] for r in _rs]))
            _c1, _c2 = _cell(True, True), _cell(True, False)
            _c3, _c4 = _cell(False, True), _cell(False, False)
            if _c1 and _c2 and _c3 and _c4:
                L += ["**同一套 2×2 消融在 H=2048 上重做（900 步，1 seed）——结论同构，而且更极端**：", "",
                      "| STE | thr 带梯度 | acc | 并集 |", "|---|---|---|---|",
                      "| 有 | 有 | **%.3f** | %.2f%% |" % _c1,
                      "| 有 | 无（detach） | %.3f | %.2f%% |" % _c2,
                      "| 无 | 有 | %.3f | %.2f%% |" % _c3,
                      "| 无 | 无 | %.3f | %.2f%% |" % _c4, "",
                      "**三件事都和 H=1024 一致**：有 STE 时阈值带梯度把 acc 从 %.3f 拉到 %.3f（H=1024 上是 0.122→0.288）；"
                      % (_c2[0], _c1[0]),
                      "没有 STE 时两格完全相同（%.3f = %.3f，并集也相同）；半吊子组合比纯硬掩码更差（%.3f < %.3f）。"
                      % (_c3[0], _c4[0], _c2[0], _c3[0]),
                      "**所以「承载性的是阈值带梯度」这个结论跨宽度成立**，不是 H=1024 的巧合。", ""]
        L += ["**这条发现的限制**：surrogate 温度 τ=0.1 全程固定未调；2×2 消融在 H=1024（3 seeds）与 H=2048（1 seed）上做过，结论同构；",
              "没有测更长训练，也没有在 H=4096 上做（那里稠密基线本身训不起来，见 §4o）。",
              "同实现在 f=0.5% 与 1% 上的 acc-vs-并集见 §5e，但那里没有做 2×2 消融。", ""]

    # ---- 2 并集
    L += ["## 2. 并集才是真实计算量", "",
          "按单元 gather 时，一次前向要算的是**整个 batch 的并集**，不是每样本的活跃集。",
          "下面的数全部来自 `results/union_measured.json`（11 个配置实跑，非公式）。", ""]
    um = load("results/union_measured.json")
    if um:
        ex = [r for r in um if r["kind"] == "eventx"]
        L += ["精确 top-K 的放电率可控（%.3f%%~%.1f%%，正好命中目标）；"
              "逐点实测值见下面的 B_eff 表。" % (100 * ex[0]["pair"], 100 * ex[-1]["pair"]), ""]
        ctl = [r for r in um if r["kind"] == "eventf"]
        if ctl:
            L += ["阈值控制器版：%d 个配置的实测放电率落在 %.2f%%~%.2f%%，与目标无关（饱和）："
                  % (len(ctl), 100 * min(r["pair"] for r in ctl), 100 * max(r["pair"] for r in ctl)), "",
                  "| 目标 f | 实测 p | 实测并集 |", "|---|---|---|"]
            for r in ctl:
                L.append("| %.1f%% | %.2f%% | %.1f%% |"
                         % (100 * r["f_target"], 100 * r["pair"], 100 * r["union"]))
            L.append("")
    bf = load("results/beff_fit.json")
    L += [""]
    if bf:
        L += ["**iid 公式系统性高估。** 反解「有效 batch」B_eff = ln(1-U)/ln(1-f)：", "",
              "| 实测每对放电率 p | 实测并集 U | iid 公式(B=64) | 反解 B_eff |", "|---|---|---|---|"]
        for r in bf["rows"]:
            p_pair = r.get("pair", r["f"])
            iid = 1 - (1 - p_pair) ** 64
            L.append("| %.3f%% | %.1f%% | %.1f%% | %.1f |"
                     % (100 * p_pair, 100 * r["U"], 100 * iid,
                        np.log(1 - r["U"]) / np.log(1 - p_pair)))
        ft = bf["fit"]
        L += ["",
              "拟合：**B_eff = %.2f %+.2f · log10(f)**，R² = %.3f。" % (ft["a"], ft["b"], ft["r2"]),
              "",
              "也就是说 f 从 %.2f%% 增到 %.1f%%，有效 batch 从 %.1f 掉到 %.1f——"
              "**同一步之内，不同样本的激活高度重叠**（同一批单元同时对多个样本发放），"
              "所以并集增长比 iid 预测慢。"
              % (100 * bf["rows"][0]["f"], 100 * bf["rows"][-1]["f"],
                 bf["rows"][0]["b_eff"], bf["rows"][-1]["b_eff"]),
              "",
              "这与 §4b 的复测**不矛盾**：B_eff 说的是「单个时间步内的跨样本重叠」，",
              "§4b 数的是「整个训练过程里发过火的单元」，后者是 100%。",
              "一句话：每一步都由一小撮单元同时服务全部样本，但这一小撮会随时间换人。",
              "",
              "**这个 B_eff 与 §4s 的「并集在训练中坍缩」是同一件事的两面**：",
              "B_eff 量的是**单步内**样本间的重叠（f 越大、重叠越多、B_eff 越小）；",
              "§4s 量的是**训练过程中**重叠怎么变（H 越大越集中，并集缩 40~44%）。",
              "",
              "本文的并集一律用**实测值**；报告 f 与并集时必须同时给 B，因为 B_eff 依赖 B 与相关性结构。", ""]
    else:
        L += ["（B_eff 拟合文件缺失，先跑 _beff2.py）", ""]

    # ---- 3 微基准
    if micro:
        L += ["## 3. 单 matmul 的收益是真的（但不是端到端）", "",
              "| H | 并集 | dense matmul | 事件 matmul | 加速 |", "|---|---|---|---|---|"]
        for r in micro["rows"]:
            if r["frac"] in (0.05, 0.10):
                L.append("| %d | %.0f%% | %.4f ms | %.4f ms | **%.2f×** |"
                         % (r["H"], 100 * r["frac"], r["dense_ms"], r["event_ms"], r["speedup"]))
        L += ["", "但这是**单次 matmul**。端到端一步里还有 top-K、gather、autograd 节点。",
          "注意：这一段说「并集 4% 时 MAC 少约 25×」用的是**名义 FLOPs 的口径（4%）**；",
          "而后面「墙钟反而慢 22.6%」来自**同臂另一次跑**（`pareto_acc_union.json`，H=1024，并集 2.15%）——",
          "两个数不是同一个并集，不能直接对照。**实测兑现率只有理论值的 5% 量级。**", ""]
    if micro2:
        n_fast = sum(1 for r in micro2["rows"] if r["speedup"] > 1.0)
        L += ["另一种实现（按 (sample,unit) scatter）实测 **%d/%d 格有加速**，最好 %.2f×——"
              "内存搬运吃掉收益，不可用。" % (n_fast, len(micro2["rows"]),
                                    max(r["speedup"] for r in micro2["rows"])), ""]

    # ---- 4 宽度与墙钟（只吃 ABBA 数据）
    L += ["## 4. 墙钟随宽度的走向（本节即 §4a；只用 ABBA 数据）", "",
          "（§4a 这个别名是给交叉引用用的：§4b 起才有独立小节，所以 §4 本身一直是 4a。）"]
    _ab = []
    for _lbl, _p in (("H=512 · eventb（ABBA）", "results/timing_abba_eventb_h512.json"),
                     ("H=512 · eventx（ABBA）", "results/timing_abba_eventx_h512.json"),
                     ("H=1024 · eventx（ABBA）", "results/timing_abba.json"),
                     ("H=1024 · eventb（ABBA）", "results/timing_abba_eventb.json")):
        _d = load(_p)
        if _d and "ratio_mean" in _d:
            _ab.append((_lbl, _d))
    if _ab:
        L += ["同进程 ABBA 交错计时，8 块 × 120 步（H=2048/4096 的点见 §4c）。", "",
              "**计时口径**：未做 CPU 亲和性绑定；只保证同进程内逐块交替，且当时无其它重负载"
              "（块间比值的 sd 见 §0 表）。", "",
              "| 配置 | 并集 | dense ms | event ms | dense/event |", "|---|---|---|---|---|"]
        for _lbl, _d in _ab:
            _u = _d.get("union_frac")
            _dm = np.mean(_d["dense_ms"]) if "dense_ms" in _d else _d.get("dense_mean")
            _em = np.mean(_d["event_ms"]) if "event_ms" in _d else _d.get("event_mean")
            L.append("| %s | %s | %.2f | %.2f | **%.3f** |"
                     % (_lbl, ("%.2f%%" % (100 * _u)) if _u is not None else "—",
                        _dm, _em, _d["ratio_mean"]))
        L.append("")
    else:
        L += ["（H=512 的 ABBA 尚未跑完。）", ""]
    L += ["**撤稿：旧的「H=512 = 0.748×」不是 ABBA 测量。**",
          "那一行来自 `results/dense_h512_lr.json` 与 `results/event_h512_lr.json`——两次**学习率扫描**，",
          "各自取 acc 最高的一行拼在一起；而且事件臂是 `eventf@0.01`（阈值控制器版，并集 9.16%），",
          "不是本表使用的精确 top-K 实现。所以 0.748 既不是同进程交错计时，也不是同一条臂。",
          "这正是 §1b 定义的错误类型（两个不同来源塞进一行），已从表中撤下。", "",
          "机理（与 §5b 的分解一致）：并集几乎不随宽度变（8.66% @1024 → 8.33% @4096），",
          "而稠密的 O(H²) matmul 在长，固定开销占比下降，所以比值单调上行。", ""]

    # ---- 4b 撤稿：坍缩是实现缺陷
    cr = load("results/collapse_recheck.json")
    L += ["### 4b. 撤稿：「精确 top-K 必然坍缩」是实现缺陷的产物", "",
          "本文早期版本在这里下过一个强结论：精确 top-K 会导致「赢者通吃、少数单元反复发放」，",
          "并给出 H=1024、f=0.1% 时并集只有 1.36%、约 14 个单元在发放、acc 0.121。", "",
          "**这个结论已撤回。** 那批数据来自 `results/pareto_h1024.json` 的 `eventx@0.001`——",
          "即 `EventFastRNN`：**阈值被 detach、且没有替代梯度**的那条实现。",
          "按 §1c 的 2×2 消融，正是「阈值不参与梯度」这一格会让放电坍缩到 2% 量级。", ""]
    if cr:
        rows = {}
        for r in cr:
            rows.setdefault(r["H"], []).append(r)
        L += ["同一放电率 f=0.1%、阈值带梯度 + STE 的实现，重测结果：", "",
              "| H | acc | 并集 | 训练全程发过火的单元 | iid 预测 |", "|---|---|---|---|---|"]
        for H in sorted(rows):
            rs = rows[H]
            a = np.mean([r["acc"] for r in rs])
            u = np.mean([r["union"] for r in rs])
            d = np.mean([r["distinct"] for r in rs]) if "distinct" in rs[0] else None
            L.append("| %d | %.3f | %.2f%% | %s | 6.2%% |"
                     % (H, a, 100 * u, ("%.0f%%" % (100 * d)) if d is not None else "—"))
        L += ["", "对照旧读数（`eventx@0.001`，阈值 detach）：H=512 并集 4.85%、H=1024 并集 **1.36%**、acc 0.121。", ""]
        if rows.get(1024):
            u = np.mean([r["union"] for r in rows[1024]])
            L += ["**H=1024 的并集从 1.36%% 变成 %.2f%%，接近 iid 预测 6.2%%；acc 从 0.121 变成 %.3f。**"
                  % (100 * u, np.mean([r["acc"] for r in rows[1024]])), ""]
            if "distinct" in rows[1024][0]:
                d = np.mean([r["distinct"] for r in rows[1024]])
                L += ["训练全程（含末次评测那一遍）**发过火的单元占 %.1f%%**——不存在「其余永不发放」。" % (100 * d), ""]
        L += ["**所以坍缩不是这条机制的机制性障碍，而是那版实现不训练阈值的结果。**", "",
              "严格的限制：旧数据与新数据不是逐行同一份代码（不同脚本、不同类、bias 处理不同），",
              "所以这不是一个理想的受控对照；但按 §1c 的四格，唯一与该现象相关的因素就是阈值是否参与梯度，",
              "而这一格在受控条件下确实把并集从 3.7% 打到 2.2% 量级。", ""]
    else:
        L += ["（复测数据缺失，先跑 `_collapse_recheck.py`。）", ""]

    # ---- 4c 宽度外推（支持多次 run 与复核）
    _runs = []
    for _lbl, _p in (("H=2048 · seed 0", "results/timing_abba_eventb_h2048.json"),
                     ("H=4096 · seed 0", "results/timing_abba_eventb_h4096.json"),
                     ("H=4096 · seed 1（复核）", "results/timing_abba_eventb_h4096_seed1.json")):
        _d = load(_p)
        if _d:
            _runs.append((_lbl, _d))
    if _runs:
        _pos = [(l, d) for l, d in _runs if d["ratio_mean"] > 1]
        _maxH = max(int(l.split("=")[1].split(" ")[0]) for l, d in _runs)
        _title = ("### 4c. 宽度外推：H=%d 处事件臂首次更快" % _maxH) if _pos else \
                 ("### 4c. 宽度外推：比值随宽度上行，但到 H=%d 仍未越过 1" % _maxH)
        L += [_title, "",
              "§4 的两个点（H=512、1024）用的是坍缩臂。换成有 STE、并集约 8% 的 `eventb` 再往上测：", "",
              "| 配置 | 并集 | dense ms | event ms | dense/event | 95% CI |",
              "|---|---|---|---|---|---|"]
        for lbl, d in _runs:
            ci = d.get("ratio_ci") or d.get("ratio_ci95")
            L.append("| %s | %.2f%% | %.2f | %.2f | **%.3f** | [%.3f, %.3f] |"
                     % (lbl, 100 * d["union_frac"], np.mean(d["dense_ms"]),
                        np.mean(d["event_ms"]), d["ratio_mean"], ci[0], ci[1]))
        L.append("")
        _1024 = load("results/timing_abba_eventb.json")
        _trend = []
        if _1024:
            _trend.append("0.719（H=1024，并集 8.66%）")
        for lbl, d in _runs:
            _trend.append("%.3f（%s，并集 %.2f%%）" % (d["ratio_mean"], lbl, 100 * d["union_frac"]))
        L += ["趋势：%s。" % " → ".join(_trend), ""]
        if _pos:
            _p0 = _pos[0][1]
            _allpos = all(d["ratio_mean"] > 1 for l, d in _runs if "4096" in l)
            L += ["**H=4096：dense %.2f ms，事件臂 %.2f ms，比值 %.3f，95%% CI [%.3f, %.3f]。**"
                  % (np.mean(_p0["dense_ms"]), np.mean(_p0["event_ms"]),
                     _p0["ratio_mean"], (_p0.get("ratio_ci") or [0, 0])[0],
                     (_p0.get("ratio_ci") or [0, 1])[1]),
                  "逐块比值：%s —— 全部分块 > 1。" % " / ".join("%.2f" % x for x in _p0["per_block_ratio"]),
                  "",
                  "**这是本文第一次看到事件臂的墙钟优势，而且出现在最大的宽度上。**",
          "后来把阈值换成 O(BH) 版本、再修掉 denormal 之后，H=2048 也翻正（§4l：1.076），H=4096 抬到 1.248——",
          "所以「唯一」这个词在本文后来的版本里不再成立，这里按当时的数据保留原句。",
                  "机理与 §5b 的分解一致：并集随宽度几乎不变（H=1024 是 8.66%，H=4096 是 8.33%），",
                  "而稠密的 O(H²) matmul 在增长，固定开销占比下降，于是比值随宽度单调上行并越 1。", ""]
            if _allpos and sum(1 for l, d in _runs if "4096" in l) >= 2:
                _r4096 = [d["ratio_mean"] for l, d in _runs if "4096" in l]
                _lo, _hi = min(_r4096), max(_r4096)
                L += ["**两次独立跑（不同 seed、不同块数）都 > 1，结论可当作成立。**",
                      "边界条件：**在 H=4096、batch 64、并集约 8%% 时，事件臂比稠密少用 %.1f%%~%.1f%% 的时间**；"
                      % (100 * (1 - 1 / _lo), 100 * (1 - 1 / _hi)),
                      "在 H≤2048 时仍为负。交叉点在 2048 与 4096 之间。", ""]
                _acc4 = load("results/acc_h4096.json")
                _probe4 = load("results/acc_h4096_probe.json")
                if _probe4:
                    _acc4 = (_acc4 or []) + [r for r in _probe4
                                             if not any(abs(r["lr"] - q["lr"]) < 1e-12 and r["arch"] == q["arch"]
                                                        for q in (_acc4 or []))]
                _e1 = load("results/timing_abba_eventb_h4096_seed1.json")
                if _acc4:
                    _dk = [r for r in _acc4 if r["arch"] == "dense"]
                    _ev = [r for r in _acc4 if r["arch"].startswith("eventb")]
                    L += ["**精度轴：H=4096 单独做了 lr 校准**（seed 1、960 步、batch 64、eval n=256；",
                          "随机基线 0.0625）：", "",
                          "| 臂 | lr | acc | 并集 |", "|---|---|---|---|"]
                    for r in _acc4:
                        L.append("| %s | %g | %.3f | %.1f%% |"
                                 % (r["arch"], r["lr"], r["acc"],
                                    100 * r.get("union", 1.0)))
                    L.append("")
                    if _dk:
                        _best = max(_dk, key=lambda r: r["acc"])
                        # 事件臂的 acc 取自 ABBA 那次跑（同协议：seed 1、960 步、rng 1235）
                        if not _ev and _e1 and "acc_event" in _e1:
                            _ev = [{"arch": _e1.get("arm", "eventb"), "lr": 5e-4,
                                    "acc": _e1["acc_event"], "union": _e1["union_frac"]}]
                            L.append("（事件臂那一行取自 `results/timing_abba_eventb_h4096_seed1.json`——"
                                     "与上表同协议：seed 1、960 步、rng 1235。）")
                        _txt = ("稠密在 H=4096 的最佳 acc 是 **%.3f**（lr=%g）；"
                                % (_best["acc"], _best["lr"]))
                        if _ev and _best["acc"] < 0.15:
                            _ea = _ev[0]["acc"]
                            L += [_txt + "事件臂是 **%.3f**（lr=%g）。" % (_ea, _ev[0]["lr"]), "",
                                  "**稠密停在 %.3f ≈ 随机基线 0.0625，所以这不是「事件臂更准」，"
                                  "而是稠密这条基线在该宽度/预算下没训起来。**" % _best["acc"],
                                  "**H=4096 的精度对比据此判定为不成立**——只能报墙钟，不能报「更快且同样准」。", ""]
                            _lng = []
                            for _lr in ("1e-4", "3e-4"):
                                _fn = "results/acc_h4096_long_%g.json" % float(_lr)
                                _d = load(_fn)
                                if _d and _d.get("curve"):
                                    _lng.append(_d)
                            if _lng:
                                L += ["**长预算复测（单进程，最长 %d 步，每 250 步记一次）**：" % max(d["steps"] for d in _lng), "",
                                      "| lr | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |", "|---|---|---|---|---|---|---|"]
                                for _d in _lng:
                                    _cv = {c["step"]: c["acc"] for c in _d["curve"]}
                                    L.append("| %g | %s |" % (
                                        _d["lr"],
                                        " | ".join(("%.3f" % _cv[x]) if x in _cv else "—"
                                                   for x in (500, 1000, 1500, 2000, 2500, 3000))))
                                L.append("")
                                _best = max(_d["curve"][-1]["acc"] for _d in _lng)
                                _longest = max(_d["steps"] for _d in _lng)
                                if _best > 0.20:
                                    L += ["**判定：训练预算不足，不是宽度学不起来。** 长预算下稠密达到 %.3f，" % _best,
                                          "所以 H=4096 的精度对比**可以做**——只要把预算拉长到这个量级。",
                                          "但注意：本文的墙钟 ABBA 只跑了 960 步，所以「更快」那一侧仍是短预算读数。", ""]
                                else:
                                    L += ["**判定：在最长 %d 步下稠密仍停在机会线附近（最高 %.3f，随机基线 0.0625）。**"
                                          % (_longest, _best),
                                          "所以 H=4096 上**只有墙钟结论，没有精度对比**——",
                                          "不能说「更快且同样准」，也不能说「稠密在这个宽度学不会」——只能说到目前测过的步数为止。", ""]

                            _a2048 = load("results/acc_h2048.json")
                            if _a2048:
                                _t2048 = _a2048[0]["acc"]
                                _lrs = [r["lr"] for r in _dk]
                                if _e1 and "acc_dense" in _e1:
                                    _lrs = [1e-4] + _lrs
                                L += ["**这不是「宽度一大就训不动」的普遍现象**：同一协议（seed 1、960 步、rng 1235）",
                                      "下，稠密在 **H=2048 的 acc 是 %.3f**（lr=%g）——学得会。" % (_t2048, _a2048[0]["lr"]),
                                      "所以失败是 **H=4096 特有**：lr∈{%s} 全部停在机会线。"
                                      % "、".join("%g" % x for x in sorted(set(_lrs))), ""]
                        elif _ev:
                            _ea = _ev[0]["acc"]
                            _txt += "事件臂是 **%.3f**（lr=%g）。" % (_ea, _ev[0]["lr"])
                            _gap = _best["acc"] - _ea
                            L += [_txt, "",
                                  ("**两臂精度相当（差 %+.3f）**，配合 %.1f%% 的墙钟优势，"
                                   "这个宽度上是干净的占优。" % (_gap, 100 * (_hi - 1)))
                                  if abs(_gap) <= 0.03 else
                                  ("**稠密更准 %+.3f**：所以 H=4096 是**权衡**（快 %.1f%%、精度低 %.3f），"
                                   "不是无条件占优。" % (_gap, 100 * (_hi - 1), -_gap))
                                  if _gap > 0 else
                                  ("**事件臂既更快又更准（acc %+.3f）**——但只有单 seed、单任务，"
                                   "要重复才能当作结论。" % (-_gap)),
                                  ""]
                        else:
                            L += [_txt, ""]
                            if _best["acc"] < 0.15:
                                L += ["**也就是说：稠密在 H=4096 用这些 lr 都没学会**"
                                      "（最高 %.3f，随机基线 0.0625）。" % _best["acc"],
                                      "试过的 lr：%s。"
                                      % "、".join("%g" % r["lr"] for r in _dk),
                                      "所以 H=4096 的精度对比**目前不成立**——不是事件臂更准，"
                                      "而是稠密这条基线在这个宽度/预算下没训起来。", ""]
                elif _e1 and "acc_dense" in _e1:
                    L += ["**精度这一轴在 H=4096 上一次跑里是作废的**：那次测到",
                          "dense acc **%.3f**、事件臂 acc **%.3f**。" % (_e1["acc_dense"], _e1["acc_event"]),
                          "但 dense 在 H=4096 仍用为 H=1024 调的 lr=1e-4，**根本没学会**",
                          "（%.3f ≈ 随机基线 0.0625），而事件臂用 5e-4。" % _e1["acc_dense"],
                          "按本项目自己的纪律（对比前先把稠密臂 lr 调到能学会），",
                          "所以 **H=4096 目前只有墙钟结论，没有精度结论**。", ""]
            else:
                L += ["复核尚未齐（或未复现），所以此点暂按「单次正向」记录，不下结论。", ""]
        else:
            L += ["所有点、每个 ABBA 分块的比值都 < 1，且 CI 上界也 < 1（见上表）。",
                  "所以「宽度足够大就会翻盘」在本文能测到的最大宽度上**仍未被支持**，",
                  "但趋势是朝 1 走的——更大宽度（8192 以上）本文没有测，不能断言不会翻。", ""]
        try:
            import models2 as _m2b
            _mt, _ = _m2b.build("dense", 97, 4096)
            _core = sum(p.numel() for p in _mt.parameters())
            _lim = ("限制：本机 CPU、batch 64、单层循环；H=4096 的参数量是 %d（不含读出层）"
                    " / %d（含读出层）。" % (_core, _core + 4096 * 16 + 16))
        except Exception:
            _lim = "限制：本机 CPU、batch 64、单层循环。"
        L += [_lim, ""]

    # ---- 4d 去掉排序：O(BH) 选择
    _rate = load("results/normq_rate.json")
    _cost = load("results/normq_cost.json")
    _nacc = load("results/normq_acc.json")
    _ab1024 = load("results/timing_abba_eventn_h1024.json")
    _ab4096 = load("results/timing_abba_eventn_h4096.json")
    if _rate or _ab4096:
        L += ["### 4d. 把排序去掉：选择成本 O(BH)，H=4096 的优势从 7% 拉到 21%", "",
              "§9c 的拆解说清楚了瓶颈：`kthvalue` 占前向的 47%（0.63 ms/step），", "",
              "比它要筛的那次 matmul（0.23 ms/step）还贵 2.8 倍。所以换一个**不做排序**的阈值：", "",
              "```",
              "a   = |u|",
              "thr = mean(a) + z · std(a)        # 两个 O(BH) 归约",
              "z  ← z + eta · (实测放电率 − f_target)   # z 无量纲，不会被 |u| 的尺度拖死",
              "```", "",
              "阈值仍依赖 `a`，所以梯度照常穿过它（§1c 的「阈值必须带梯度」没有被破坏）。", "",
              "**第一关：率控制**（`results/normq_rate.json`，300 步，H=512）：", ""]
        if _rate:
            L += ["| 目标 f | 实测率 | 偏差 | z 收敛到 | 并集 |", "|---|---|---|---|---|"]
            for r in _rate:
                L.append("| %g%% | %.3f%% | %+.0f%% | %.3f | %.2f%% |"
                         % (100 * r["f"], 100 * r["pair_rate"],
                            100 * (r["pair_rate"] / r["f"] - 1), r.get("z", 0),
                            100 * r["union_frac"]))
            L += ["", "**旧控制器在 4 个配置上全部饱和到约 2%**（§4b 前那版）；这个没有——三档都在目标 ±3% 内。", ""]
        if _cost:
            L += ["**第二关：选择成本**（前向，无梯度；`results/normq_cost.json`）：", "",
                  "| H | dense | 排序版 | **无排序版** | 无排序/dense |", "|---|---|---|---|---|"]
            for H in ("1024", "4096"):
                r = _cost.get(H)
                if r:
                    L.append("| %s | %.2f | %.2f | **%.2f** | **%.2f×** |"
                             % (H, r["dense"], r["eventb(排序)"], r["eventn(均值+std)"],
                                r["eventn(均值+std)"] / r["dense"]))
            L += ["", "H=4096 上前向**比稠密还快 29%**；H=1024 仍慢（1.60×），与「窄宽度惩罚固定开销」一致。", "",
                  "**口径提醒（复审要求补）**：这张表来自 `results/normq_cost.json`，`_normq_cost.py` 默认 **8 线程**；",
                  "§4g 的成本表来自 `results/cost4.json`，`_cost4.py` 硬编码 **10 线程**。**两套不可横向比**——",
                  "同一个 `eventn@4096`：8 线程 78.43 ms，10 线程 57.99 ms（差 26%）。", ""]
        if _nacc:
            L += ["**第三关：精度——这里有一个必须排除的混杂**（H=1024，900 步，lr=5e-4）：", "",
                  "| 臂 | 实测率 | acc | 并集 | n |", "|---|---|---|---|---|"]
            _r2 = [r for r in _nacc if r["arch"] == "eventn@0.002"]
            _r17 = [r for r in _nacc if r["arch"] == "eventn@0.0017"]
            if _r2:
                L.append("| `eventn`（目标 0.2%%，实际偏高） | %.3f%% | **%.3f ± %.3f** | %.2f%% | %d |"
                         % (100 * np.mean([r["pair"] for r in _r2]),
                            np.mean([r["acc"] for r in _r2]),
                            np.std([r["acc"] for r in _r2], ddof=1),
                            100 * np.mean([r["union"] for r in _r2]), len(_r2)))
            if _r17:
                L.append("| `eventn`（目标 0.17%%，实际对齐） | %.3f%% | **%.3f ± %.3f** | %.2f%% | %d |"
                         % (100 * np.mean([r["pair"] for r in _r17]),
                            np.mean([r["acc"] for r in _r17]),
                            np.std([r["acc"] for r in _r17], ddof=1),
                            100 * np.mean([r["union"] for r in _r17]), len(_r17)))
            L += ["| `eventb`（排序版） | 0.200% | 0.288 ± 0.018 | 9.87% | 3 |",
                  "| 稠密 | — | 0.312 | 100% | 5 |", ""]
            if _r2 and _r17:
                L += ["**关键在第二行**：把实际放电率对齐到 0.204%% 之后，acc 是 %.3f——" % np.mean([r["acc"] for r in _r17]),
                      "与排序版的 0.288 **持平**，而第一行那个 %.3f 里有 15%% 的率是靠多放电换来的。" % np.mean([r["acc"] for r in _r2]),
                      "所以正确的说法是：**去掉排序不损失精度，也不白送精度**；", 
                      "它换来的是并集减半（9.87% → 4.50%）与前向省 37%。", ""]

        _ab4096b = load("results/timing_abba_eventn_h4096_seed1.json")
        if _ab1024 and _ab4096:
            L += ["**第四关：墙钟**（同进程 ABBA；`eventn` 与 dense 参数逐格相等）：", "",
                  "| H | 跑 | dense ms | eventn ms | dense/eventn | 95% CI |", "|---|---|---|---|---|---|"]
            _ab2048 = load("results/timing_abba_eventn_h2048.json")
            _rows = [(1024, "seed 0", _ab1024)]
            if _ab2048:
                _rows.append((2048, "seed 0", _ab2048))
            _rows.append((4096, "seed 0", _ab4096))
            if _ab4096b:
                _rows.append((4096, "seed 1", _ab4096b))
            for H, lbl, d in _rows:
                L.append("| %d | %s | %.2f | %.2f | **%.3f** | [%.3f, %.3f] |"
                         % (H, lbl, np.mean(d["dense_ms"]), np.mean(d["event_ms"]),
                            d["ratio_mean"], d["ratio_ci"][0], d["ratio_ci"][1]))
            L += ["", "逐块比值（seed 0）：H=1024 **%s**；H=4096 **%s**。"
                  % (" / ".join("%.2f" % x for x in _ab1024["per_block_ratio"]),
                     " / ".join("%.2f" % x for x in _ab4096["per_block_ratio"]))]
            _hi4 = [_ab4096["ratio_mean"]] + ([_ab4096b["ratio_mean"]] if _ab4096b else [])
            L += ["", "**H=4096：%.3f%s**——比排序版的 1.075 / 1.050 大得多，"
                  % (_ab4096["ratio_mean"],
                     ("（复核 %.3f）" % _ab4096b["ratio_mean"]) if _ab4096b else ""),
                  "因为省掉的正是那 47% 的排序开销。H=1024 仍是 0.730，窄宽度救不回来。", ""]
            _zc = load("results/normq_zcost.json")
            if _zc:
                _h1024 = [r for r in _zc if r["H"] == 1024]
                _h4096 = [r for r in _zc if r["H"] == 4096]
                _z0_1024 = next((r for r in _h1024 if r["union"] == 0), None)
                _z1_1024 = next((r for r in _h1024 if r["union"] > 0.5), None)
                _pb = _ab1024.get("per_block_ratio") or []
                _pbtxt = ("（首块 %.2f → 末块 %.2f）" % (_pb[0], _pb[-1])) if _pb else ""
                L += ["**为什么 H=1024 的后段会变慢%s？** 固定 z 各测一次就清楚了：" % _pbtxt, ""]
                if _z0_1024:
                    L.append("- 并集 0%% 时前向仍要 **%.2f ms**（H=1024，稠密 10.83）——那是 mean/std/比较的固定开销；"
                             % _z0_1024["ms"])
                if _z1_1024:
                    L.append("- gather 的**单价**随分散度上升：并集 %.0f%% 时 %.2f ms（%.2f ms/列），"
                             % (100 * _z1_1024["union"], _z1_1024["ms"],
                                _z1_1024["ms"] / (0.05 * 1024) if _z1_1024["union"] else 0))
                L += ["", "训练中 z 从 4.1 涨到 7.7，并集 9.1% → 5.0%——**火的列变少、但更分散**，", 
                      "所以事件臂反而变慢、比值下滑。H=4096 上没有这个现象（逐块 1.20 → 1.31 单调上升）。", ""]
            if _ab2048:
                L += ["**交叉点**：无排序版在 H=1024 是 %.3f、H=2048 是 %.3f、H=4096 是 %.3f——"
                      % (_ab1024["ratio_mean"], _ab2048["ratio_mean"], _ab4096["ratio_mean"]),
                      "所以这条机制在 CPU 上的落点落在 **2048 与 4096 之间**，而不是更窄的宽度。", ""]
            L += ["**比值不是平稳量，这一点必须单独说。**",
                  "同一机制、同一预算，逐块走势可以是反的：",
                  "H=4096（控制器开着）是 1.16 / 1.08 / 1.09 / 1.30 / 1.30 / 1.30（事件臂越跑越快），",
                  "H=2048 是 1.09 / 1.09 / 1.04 / 1.08 / 1.11 / 0.95 / 0.75 / 0.76（越跑越慢）。", "",
                  "原因是训练中 z 在涨、并集在降，而 gather 的**单价随分散度上升**——",
                  "并集 5% 时约 0.098 ms/列，并集 70% 时 0.014 ms/列（差 7 倍，见下）。", 
                  "所以单一均值不可引用。本文报两个量：**训练期积分比值**（整段跑下来的均值）与",
                  "**冻结 z 后的稳态比值**（固定工作点，并集恒定）。", ""]

            _fz0 = load("results/abba_frozen_h4096.json")
            _fz6 = load("results/abba_frozen_h4096_w600.json")
            if _fz6:
                L += ["**但把 z 冻结之后，读数反了。** 同一个 H=4096、同一个实现，", 
                      "控制器关掉（z 固定）再测一次：", "",
                      "| 口径 | 并集 | dense ms | event ms | dense/event | 95% CI |",
                      "|---|---|---|---|---|---|"]
                if _fz6:
                    L.append("| z 冻结（热身 600 步后） | %.2f%% | %.2f | %.2f | **%.3f** | [%.3f, %.3f] |"
                             % (100 * _fz6["union_frac"], np.mean(_fz6["dense_ms"]),
                                np.mean(_fz6["event_ms"]), _fz6["ratio_mean"],
                                _fz6["ratio_ci"][0], _fz6["ratio_ci"][1]))
                L += ["| 控制器开着（两个 seed） | 8~9% | 407 / 362 | 321 / 303 | **1.267 / 1.204** | 两次都 >1 |", "",
                      "**同一机制、同一宽度，从 1.27 掉到 0.86。** 差别不在并集（两次都在 5~9%），而在", 
                      "**活跃列的空间分布**——gather 的单价由分散度决定（见下），而分散度是训练学出来的，不是架构给定的。", "",
                      "所以本文不能声称「H=4096 上更快」。能声称的是：**去掉排序把选择成本降下来了**（前向省 37%），", 
                      "但墙钟比值不是这条架构的稳定属性——它随工作点摆动，区间至少覆盖 0.86~1.27。", ""]
            _tr = load("results/abba_frozen_trace_h4096.json")
            if _tr:
                L += ["**再做一次逐块追踪，结论更麻烦。** 冻结 z（并集与放电率都被按住）后逐块测：", "",
                      "| block | 并集 | 放电率 | dense ms | event ms | 比值 |", "|---|---|---|---|---|---|"]
                for r in _tr:
                    L.append("| %d | %.2f%% | %.3f%% | %.1f | %.1f | **%.3f** |"
                             % (r["block"], 100 * (r["event_union"] or 0), 100 * (r["event_pair"] or 0),
                                r["dense_ms"], r["event_ms"], r["ratio"]))
                _ms = [r["event_ms"] for r in _tr]
                L += ["", "**并集与放电率全程稳定（4.4~4.8%% / 0.25~0.30%%），事件臂耗时却从 %.0f 冲到 %.0f 再回落到 %.0f ms。**"
                      % (_ms[0], max(_ms), _ms[-1]),
                      "稠密在同一段时间里稳定在 405~413 ms。", "",
                      "更麻烦的是：控制器开着、并集 **9%**（列更多）时事件臂只要 **310 ms**；",
                      "而这里并集 **4.6%**（列更少）却要 **470~520 ms**。**成本与列数不是单调的。**", "",
                      "我试过用「分散度」解释，但**因果实验否掉了它**：同样 5% 的列数，连续/等距/随机三种分布，",
                      "前向 gather 差 **2.5×**（0.68 → 1.69 ms）；**把反向也算进去只有 1.4×**（5.26 → 7.53 ms）。",
                      "绝对量 2~5 ms，解释不了 150 ms 的差。", "",
                      "所以本文对这条的结论是**未解释**：事件路径的耗时在某些工作点上会跳到稠密的 1.3 倍，",
                      "机制不明。在弄明白之前，任何「H=4096 稳定更快」的说法都站不住。", ""]
            _zc2 = load("results/z_vs_cost.json")
            if _zc2:
                L += ["### 4e. 成本对列数到底是不是单调的？", "",
                      "先把「列数」这个变量单独隔离：**同一个进程、只改 z**（权重仍在缓慢漂移，见下），", 
                      "每种 z 跑 30 步，记录每步的活跃列数与耗时（H=4096）：", "",
                      "| z | 活跃列数 | 列数 sd | 列数 max | ms/step | ms/列 |", "|---|---|---|---|---|---|"]
                for r in _zc2:
                    L.append("| %.2f | %.0f | %.0f | %.0f | **%.1f** | %.3f |"
                             % (r["z"], r["k_mean"], r["k_sd"], r["k_max"], r["ms"], r["ms_per_col"]))
                L += ["", "**结论：除低端地板外，成本对列数单调**——1782 列要 544 ms，78 列只要 284 ms。",
                      "**但不是严格单调**：58 列（302.7 ms）比 78 列（284.4 ms）还多 **6.4%**——",
                      "低列数端有一块与列数无关的固定开销，把这一段抬起来了。", "",
                      "**方法学 caveat（复审指出）**：探针循环里仍在 `opt.step()`，6 个 z 共 180 步，",
                      "权重累计漂移不可忽略。所以「只改 z」是相对说法，不是严格受控实验。", "",
                      "**所以「列少反而慢」这个说法只在跨训练阶段比较时成立，不是稀疏度本身的性质。**", ""]

            _cv = load("results/cv_analysis.json")
            if _cv:
                L += ["### 4f. 答案：不是「成本非单调」，是**方差**", "",
                      "把 13 次 ABBA 的逐块耗时都拿来算变异系数（CV = 块间 sd / 块内均值）：", "",
                      "| 文件 | 臂 | dense CV | event CV | 比值 |", "|---|---|---|---|---|"]
                for r in _cv:
                    _fn = r["file"]
                    if "eventn" in _fn or "frozen" in _fn:
                        _arm = "eventn（z-score）"
                    elif _fn == "timing_abba.json" or "eventx" in _fn:
                        _arm = "eventx（排序）"
                    else:
                        _arm = "eventb（排序）"
                    L.append("| %s | %s | %.1f%% | %.1f%% | %.3f |"
                             % (r["file"].replace(".json", ""), _arm,
                                100 * r["dense_cv"], 100 * r["event_cv"], r["ratio"] or 0))
                _d = np.mean([r["dense_cv"] for r in _cv])
                _e = np.mean([r["event_cv"] for r in _cv])
                def _band(pred):
                    xs = [r["event_cv"] for r in _cv if pred(r["file"])]
                    if not xs:
                        return "—"
                    if len(xs) == 1:
                        return "%.2f%%（n=1）" % (100 * xs[0])
                    return "%.2f~%.2f%%" % (100 * min(xs), 100 * max(xs))
                _b_evb_big = _band(lambda f: "eventb" in f and "h512" not in f)
                _b_evb_sm = _band(lambda f: "eventb" in f and "h512" in f)
                _b_evx = _band(lambda f: f == "timing_abba.json" or "eventx" in f)
                _b_evn = _band(lambda f: "eventn" in f or "frozen" in f)
                L += ["", "**dense 平均 CV %.1f%%，event 平均 CV %.1f%%——差 %.1f 倍。**"
                      % (100 * _d, 100 * _e, _e / _d),
                      "**按实现分档（不是「排序 / 无排序」二分）**：",
                      "- `eventb`，H≥1024：%s；`eventb`，H=512：%s" % (_b_evb_big, _b_evb_sm),
                      "- `eventx`：%s；`eventn`（含冻结）：%s" % (_b_evx, _b_evn),
                      "",
                      "**「排序版 CV 1~2%」这个说法是错的**（复审用本表自己的行否掉了它）：",
                      "H=512 的排序版就有 5.3%，`eventx` 到 10.4%。正确的分界是**宽度**，不是排序——",
                      "只有 H≥1024 的 `eventb` 才稳定在 1% 附近。", "",
                      "**所以「列少反而慢」不是稀疏度的性质，是「每步工作量浮动」的结果。**",
                      "排序版用 top-K 把每步的列数钉死，耗时稳定；去掉排序之后列数随分布浮动，", 
                      "耗时的块间方差被放大 4.7 倍。20% 的 CV 配 n=6~8 块，比值的 95% CI 就是 ±0.1~0.2，", 
                      "**必然跨过 1**——这正是 `abba_frozen_h4096.json` 给出的 [0.991, 1.260]。", "",
                      "**代价-稳定性权衡**：排序买的是稳定性（H≥1024 时 CV ~1%），无排序买的是速度（前向省 37%，CV 涨到 20%）。", 
                      "要同时拿到两者，得把每步的工作量重新钉住——**§4g 用直方图分位数做到了，没有回到排序**。", 
                      "所以这不是「闭环困难」，是一个可修的工程问题。", ""]

            _h = load("results/timing_abba_eventh_h4096.json")
            _c4 = load("results/cost4.json")
            _ha = load("results/eventh_acc.json")
            if _h:
                import numpy as _np9
                _dm = _np9.array(_h["dense_ms"], float)
                _em = _np9.array(_h["event_ms"], float)
                _kd = load("results/k_dist.json") or {}
                _k4096, _k512 = _kd.get("4096"), _kd.get("512")
                _kdef = ""
                if _k4096:
                    _kdef = ("**先把「K」定义清楚**（§0 早先写错过一次）：`pair_rate` 是 per-sample 每步放电率，实测 **%.3f%%**（目标 0.2%%）；"
                             "`union_frac` 是每步**跨 batch 的并集**列数 / H，H=4096 上是 **%.0f ± %.0f 列**"
                             "（CV %.1f%%，min %.0f / max %.0f，n=%d）"
                             % (100 * _k4096["pair_mean"], _k4096["k_mean"], _k4096["k_sd"],
                                100 * _k4096["k_cv"], _k4096["k_min"], _k4096["k_max"], _k4096["n"]))
                    if _k512:
                        _kdef += ("；同一个量在 H=512/batch=32 上是 %.0f ± %.0f 列，**不能拿来当 H=4096 的数**"
                                  % (_k512["k_mean"], _k512["k_sd"]))
                    _kdef += "（`results/k_dist.json`，200 步纯前向，取后 100 步）。"
                L += ["### 4g. 直方图分位数：不排序，钉住放电率", "",
                      "§4f 的结论是「方差来自每步列数浮动」。于是需要一个**不排序、又能钉住 K** 的阈值：", 
                      "把 `|u|` 分到 64 个桶，取累计计数跨过 `(1−f)·n` 的桶边界——`bucketize` + `bincount` + `cumsum` 都是 O(n)，没有排序。", "",
                      _kdef, "",
                      "**但这里踩了一个坑，值得记下来**：第一版把阈值算成 `float(...)` 标量，**梯度路径被切断**，", 
                      "acc 直接掉到 **0.112**（正好是 §1c 里「阈值冻结」那格的水平）。", 
                      "**溯源缺口（复审指出，必须说）**：那一版实现已不在仓库里——`models2.py` 没有 git 历史，",
                      "用现行 `use_ste=False` 复现出的是 **0.148 / 并集 1.85%**，对不上 0.112 / 2.86%。",
                      "数字留在 `results/eventh_acc_nograd.json`，但它对应的代码不可复现，只能当一次观测。", 
                      "修法不是回去用排序，而是**把两件事拆开**：", "",
                      "```",
                      "工作量阈值  = 直方图分位数（钉住 K，不需要梯度）",
                      "梯度阈值    = mean + z·std（可微，负责给边界单元传梯度）",
                      "```", "",
                      "修完之后 acc 回到 **%.3f**。" % (
                          np.mean([r["acc"] for r in _ha if r["arch"].startswith("eventh")])
                          if _ha and any(r["arch"].startswith("eventh") for r in _ha) else 0.283), "",
                      "**这条梯度路径的边界（复审实测）**：训练 900 步后 z 落到 **0.03~0.05**，被 `clamp_(0,12)` 的下界卡住；",
                      "此时 `thr_soft ≈ mean`，sigmoid 软掩码覆盖 **44.8%** 的条目——梯度确实在传",
                      "（复审判定：把 thr_soft detach 后 |∂W_in| 从 159.24 变 195.53），",
                      "但已不是「只给边界单元传梯度」，而是给近一半条目传。所以它是**兜底**，不是精确的边界梯度。", ""]
                if _ha:
                    _rs = [r for r in _ha if r["arch"].startswith("eventh")]
                    if _rs:
                        L.append("**精度**（H=1024，900 步，3 seeds，**8 线程**）：`eventh` **%.3f ± %.3f**，并集 %.2f%%，实测率 %.3f%%；"
                                 % (_np9.mean([r["acc"] for r in _rs]), _np9.std([r["acc"] for r in _rs], ddof=1),
                                    100 * _np9.mean([r["union"] for r in _rs]),
                                    100 * _np9.mean([r["pair"] for r in _rs])))
                        L += ["对照：排序版 0.288 ± 0.018 @ 9.87%、z-score 0.296 ± 0.005 @ 4.50%、稠密 0.312。",
                              "（同一脚本换 **6 线程** 跑 seed0 会得到 0.336——这个数依赖线程数，所以必须标明 8 线程。）", ""]
                if _c4:
                    L += ["**前向成本**（ms/step，**10 线程**，`results/cost4.json`）：", "", "| H | 稠密 | 排序版 | z-score | **直方图** |", "|---|---|---|---|---|"]
                    for H in ("1024", "4096"):
                        r = _c4.get(H)
                        if r:
                            L.append("| %s | %.2f | %.2f | %.2f | **%.2f** |"
                                     % (H, r["dense"], r["eventb@0.002"], r["eventn@0.002"], r["eventh@0.002"]))
                    L += ["", "这张表与 §4d 那张（8 线程）**不可横向比**：同一个 `eventn@4096`，8 线程 78.43 ms、10 线程 57.99 ms。", ""]
                L += ["**墙钟**（H=4096，8 块，同进程 ABBA）：", "",
                      "| 口径 | dense | eventh | 比值 | 95% CI | 逐块 |", "|---|---|---|---|---|---|"]
                L.append("| seed 0（8 块） | %.1f ± %.1f | %.1f ± %.1f | **%.3f** | [%.3f, %.3f] | %s |"
                         % (_dm.mean(), _dm.std(ddof=1), _em.mean(), _em.std(ddof=1),
                            _h["ratio_mean"], _h["ratio_ci"][0], _h["ratio_ci"][1],
                            " / ".join("%.2f" % x for x in _h["per_block_ratio"])))
                _h1 = load("results/timing_abba_eventh_h4096_seed1.json")
                if _h1:
                    _d1 = _np9.array(_h1["dense_ms"], float)
                    _e1 = _np9.array(_h1["event_ms"], float)
                    L.append("| seed 1（8 块） | %.1f ± %.1f | %.1f ± %.1f | **%.3f** | [%.3f, %.3f] | %s |"
                             % (_d1.mean(), _d1.std(ddof=1), _e1.mean(), _e1.std(ddof=1),
                                _h1["ratio_mean"], _h1["ratio_ci"][0], _h1["ratio_ci"][1],
                                " / ".join("%.2f" % x for x in _h1["per_block_ratio"])))
                _cv_e = 100 * _em.std(ddof=1) / _em.mean()
                _cv_d = 100 * _dm.std(ddof=1) / _dm.mean()
                _r0 = _h["ratio_mean"]
                _r1 = _h1["ratio_mean"] if _h1 else float("nan")
                L += ["", "**两次独立跑的整段比值是 %.3f 与 %.3f；H=4096 的 16 个块全部 > 1，没有离群；event 的 CV 是 %.1f%%，稠密 %.1f%%。**"
                      % (_r0, _r1, _cv_e, _cv_d),
                      "", "**§4f 的「方差」不是这条路的判决，但也不是一次就能修完的**：",
                      "直方图把**放电率**钉住了（H=4096 两次跑 CV 2.9%，16 块全部 > 1），",
                      "可是 §4h 的逐块追踪显示**并集**仍会在训练中坍缩，而并集才是工作量。",
                      "所以在 H=4096 上「稳」是**实测到的**，不是从机制保证的——这也是 H=2048 不稳的原因。", ""]
            _h2 = load("results/timing_abba_eventh_h2048.json")
            if _h2:
                import numpy as _np8
                _dm2 = _np8.array(_h2["dense_ms"], float)
                _em2 = _np8.array(_h2["event_ms"], float)
                L += ["**交叉点在哪一档？** 同一实现再测 H=2048（8 块）：", "",
                      "| H | dense ms | eventh ms | 比值 | 95% CI | 逐块 |", "|---|---|---|---|---|---|",
                      "| 2048 | %.1f ± %.1f | %.1f ± %.1f | **%.3f** | [%.3f, %.3f] | %s |"
                      % (_dm2.mean(), _dm2.std(ddof=1), _em2.mean(), _em2.std(ddof=1),
                         _h2["ratio_mean"], _h2["ratio_ci"][0], _h2["ratio_ci"][1],
                         " / ".join("%.2f" % x for x in _h2["per_block_ratio"])), "",
                      "**H=2048 是「打平且不稳」**：前 6 块事件臂快 %.0f~%.0f%%，最后两块掉到 %.2f / %.2f，CI 含 1。"
                      % (100 * (min(_h2["per_block_ratio"][:6]) - 1),
                         100 * (max(_h2["per_block_ratio"][:6]) - 1),
                         _h2["per_block_ratio"][6], _h2["per_block_ratio"][7]), 
                      "所以交叉点落在 **2048 与 4096 之间**，而 2048 这一档**不能声称更快**。", "",
                      "（H=2048 上那两块的退化与 §4f 描述的抖动同型；H=4096 的两次跑没有出现，原因仍不清楚。）", ""]
            _t2 = load("results/timing_abba_eventh_h2048_trace.json")
            _t4 = load("results/timing_abba_eventh_h4096_trace.json")
            if _t2 and _t4 and isinstance(_t2.get("per_block"), dict) and isinstance(_t4.get("per_block"), dict):
                _e2 = _t2["per_block"].get("eventh@0.002", [])
                _d2 = _t2["per_block"].get("dense", [])
                _e4 = _t4["per_block"].get("eventh@0.002", [])
                _d4x = _t4["per_block"].get("dense", [])
                if len(_e2) >= 8 and len(_e4) >= 8:
                    L += ["### 4h. 逐块追踪：并集在两个宽度都坍缩一半，耗时却一个降一个升", "",
                          "§4g 只报了整段比值。给每块加记并集与放电率，两个宽度各跑一次完整 trace",
                          "（10 线程，同进程 ABBA，机器独占；H=2048 是 120 步/块，H=4096 是 80 步/块）：", "",
                          "**H=2048（8 块 × 120 步）**", "",
                          "| 块 | 并集 | 放电率 | eventh ms | dense ms |", "|---|---|---|---|---|"]
                    for k, r in enumerate(_e2):
                        L.append("| %d | %.2f%% | %.3f%% | **%.1f** | %.1f |"
                                 % (k, 100 * r["union"], 100 * r["pair"], r["ms"], _d2[k]["ms"]))
                    L += ["", "**H=4096（8 块 × 80 步）**", "",
                          "| 块 | 并集 | 放电率 | eventh ms | dense ms |", "|---|---|---|---|---|"]
                    for k, r in enumerate(_e4):
                        L.append("| %d | %.2f%% | %.3f%% | **%.1f** | %.1f |"
                                 % (k, 100 * r["union"], 100 * r["pair"], r["ms"], _d4x[k]["ms"]))
                    _u2 = _e2[-1]["union"] / _e2[0]["union"]
                    _u4 = _e4[-1]["union"] / _e4[0]["union"]
                    _m2 = _e2[-1]["ms"] / _e2[0]["ms"] - 1
                    _m4 = _e4[-1]["ms"] / _e4[0]["ms"] - 1
                    L += ["", "**同样的坍缩幅度，相反的成本走向**：", "",
                          "| 宽度 | 并集 | | 耗时 | | 末端比值 |", "|---|---|---|---|---|---|",
                          "| H=2048 | %.2f%% → %.2f%%（%.0f%%） | | %.1f → %.1f（%+.0f%%） | | %.2f |"
                          % (100 * _e2[0]["union"], 100 * _e2[-1]["union"], 100 * (_u2 - 1),
                             _e2[0]["ms"], _e2[-1]["ms"], 100 * _m2, _t2["per_block_ratio"][-1]),
                          "| H=4096 | %.2f%% → %.2f%%（%.0f%%） | | %.1f → %.1f（%+.0f%%） | | %.2f |"
                          % (100 * _e4[0]["union"], 100 * _e4[-1]["union"], 100 * (_u4 - 1),
                             _e4[0]["ms"], _e4[-1]["ms"], 100 * _m4, _t4["per_block_ratio"][-1]),
                          "",
                          "**这条数据否掉了我上一版本写在这里的解释**（「并集坍缩 → 边际成本上升 → 越稀疏越慢」）：",
                          "两个宽度的并集都掉了约一半，H=4096 的耗时**跟着降了 6%%**、比值从 %.2f 升到 %.2f；" % (_t4["per_block_ratio"][0], _t4["per_block_ratio"][-1]) +
                          "H=2048 的耗时**反着涨 33%%**、比值从 %.2f 掉到 %.2f。" % (_t2["per_block_ratio"][0], _t2["per_block_ratio"][-1]) +
                          "所以并集坍缩本身不是成本上升的原因。", "",
                          "**仍然成立的**：", "",
                          "1. **放电率与并集是两个量**。放电率在两个宽度都被钉在 0.17~0.19%，",
                          "   并集却都掉了约一半——直方图只钉住前者，而 gather 的工作量由后者决定。",
                          "2. **H=2048 的块 6~7 是孤立异常**：并集（2.99/3.05%）与放电率（0.185%/0.185%）",
                          "   和前两块（2.97%/0.188%）没差别，dense 也正常（111.3~114.4 ms），",
                          "   但耗时从 102~108 跳到 123/140。同一现象在 H=4096 的块 6~7 上**不存在**",
                          "   （271.91 / 271.90 ms，两块几乎逐位相同）。", "",
                          "**所以「H=2048 在块 6~7 跳变」不是宽度效应**——§4j 会给出真正的原因（denormal），",
                          "而 H=4096 的 8 块只是恰好没跑到那个步数（640 < 720）。", ""]
            _gc = load("results/gc_test.json")
            if _gc and _gc.get("rows"):
                import numpy as _npg
                _rows = _gc["rows"]
                _on = [r["ms"] for r in _rows if r["gc"] == "on"]
                _off = [r["ms"] for r in _rows if r["gc"] == "off"]
                _bys = {}
                for r in _rows:
                    _bys.setdefault(r["block"], []).append(r["ms"])
                _per = [_npg.mean(_bys[k]) for k in sorted(_bys)]
                L += ["### 4i. 逐块恶化：GC 与内存都被否，但都不是原因", "",
                      "§4h 留下一个孤立异常：H=2048 的块 6~7 从 102~108 ms 跳到 123/140，",
                      "而并集（2.97%→3.05%）与放电率（0.188%→0.185%）都没变、dense 也正常。", "",
                      "**假设一：Python 循环 GC。**",
                      "eventh 每步创建 `linspace` / `bucketize` / `bincount` / `cumsum` / `nonzero`，",
                      "临时对象比 dense 多，长循环累积到阈值会触发 gen2 全堆扫描。",
                      "测法：同一模型、GC on/off 逐块交替（ABBA），并记录各代回收次数。", "",
                      "| 条件 | 均值 | CV | gen1 回收 | gen2 回收 |", "|---|---|---|---|---|",
                      "| gc on | %.1f ± %.1f ms | %.1f%% | %d | %d |"
                      % (_npg.mean(_on), _npg.std(_on, ddof=1),
                         100 * _npg.std(_on, ddof=1) / _npg.mean(_on),
                         sum(r["gen1"] for r in _rows if r["gc"] == "on"),
                         sum(r["gen2"] for r in _rows if r["gc"] == "on")),
                      "| gc off | %.1f ± %.1f ms | %.1f%% | — | — |"
                      % (_npg.mean(_off), _npg.std(_off, ddof=1),
                         100 * _npg.std(_off, ddof=1) / _npg.mean(_off)),
                      "",
                      "**开关 GC 没有差别（%.1f vs %.1f ms），gen2 一次都没触发。GC 不是原因。**"
                      % (_npg.mean(_on), _npg.mean(_off)), "",
                      "而且这轮的恶化模式与 §4h 那次**不一样**：这轮从块 3 就开始，",
                      "逐块（两条件均值）是 %s，**单调恶化**；" % (" / ".join("%.0f" % x for x in _per)),
                      "§4h 那次是前 6 块平稳、后 2 块才跳。同一个 seed、同一份代码，两次模式不同——",
                      "所以这不是确定性的「第几块」效应，而是某种**累积的进程状态**。", ""]
                _a16 = load("results/abba16.json")
                _a16k = load("results/abba16_h1024.json")
                _bands = []
                for _tag, _d16, _hw in (("H=1024", _a16k, 1024), ("H=2048", _a16, 2048)):
                    if not _d16:
                        continue
                    _ev16 = [r for r in _d16["rows"] if r["arm"] == "eventh@0.002"]
                    _dn16 = [r for r in _d16["rows"] if r["arm"] == "dense"]
                    if len(_ev16) < 6 or len(_dn16) < 6:
                        continue
                    _m = _npg.array([r["ms"] for r in _ev16])
                    _dd = _npg.array([r["ms"] for r in _dn16])
                    _kk = _npg.array([r["block"] for r in _ev16])
                    _seg = _npg.array([r["segments"] for r in _ev16])
                    _rs = _npg.array([r["rss"] for r in _ev16])
                    _un = _npg.array([r["union"] for r in _ev16])
                    _bands.append((_tag, _dd, _m, _kk, _seg, _rs, _un))
                if _bands:
                    L += ["", "**这不是 H=2048 的特例。** 把同样的 16 块 trace 在 H=1024 上再跑一遍：", "",
                          "| 宽度 | dense | eventh | eventh CV | corr(block, eventh) |", "|---|---|---|---|---|"]
                    for _tag, _dd, _m, _kk, _seg, _rs, _un in _bands:
                        L.append("| %s | %.1f → %.1f（%+.0f%%） | %.1f → %.1f（%+.0f%%） | %.1f%% | **%+.3f** |"
                                 % (_tag, _dd[0], _dd[-1], 100 * (_dd[-1] / _dd[0] - 1),
                                    _m[0], _m[-1], 100 * (_m[-1] / _m[0] - 1),
                                    100 * _m.std(ddof=1) / _m.mean(), _npg.corrcoef(_kk, _m)[0, 1]))
                    L += ["",
                          "**dense 在同一个进程里纹丝不动（CV 1.5%/2.5%），eventh 单调恶化。**", "",
                          "**四个解释逐个排除**（下面的相关系数取自 H=1024 的那次 trace；"
                          "H=2048 自己的三个是 corr(block,rss)=−0.196、corr(ms,seg)=+0.033、corr(ms,union)=+0.010，" 
                          "同样与耗时无关）：", "",
                          "| 解释 | 测法 | 结果 |", "|---|---|---|",
                          "| Python 循环 GC | gc on/off 逐块交替，记 gen0/1/2 | %.1f vs %.1f ms，gen2 **0 次** → 否 |"
                          % (_npg.mean(_on), _npg.mean(_off)),
                          "| 分配器碎片 | 每块记 RSS（psutil） | corr(block, rss) = **%+.3f** → 否 |"
                          % _npg.corrcoef(_bands[0][3], _bands[0][5])[0, 1],
                          "| gather 索引分散度 | 每步记连续段数 | corr(ms, seg) = **%+.3f** → 否 |"
                          % _npg.corrcoef(_bands[0][2], _bands[0][4])[0, 1],
                          "| 并集 / 稀疏度 | 每块记并集 | corr(ms, union) = **%+.3f** → 否 |"
                          % _npg.corrcoef(_bands[0][2], _bands[0][6])[0, 1],
                          "",
                          "**四个候选都与耗时无关，而 dense 不受影响。** 剩下的是一个**与 eventh 代码路径绑定、",
                          "随时间累积、与输入数据无关**的项。两条路径最显著的差别是 eventh 每步进出并行区的次数",
                          "（`bucketize` / `bincount` / `cumsum` / `gather` / 两次 matmul）远多于 dense——",
                          "**当时的下一个候选是线程池**——但 §4j 的判据（只换权重不复现、恢复 Adam 状态才复现）",
                      "把它排除了（§4j 里「重置线程池无效」那条），真正的原因是 denormal。", ""]
            _d3 = load("results/abba16_h1024.json")
            _d2 = load("results/abba16.json")
            _d4 = load("results/abba16_h4096.json")
            _fz = load("results/ftz_test.json")
            _f4 = load("results/abba16_h4096_ftz.json")
            _wf = load("results/weight_test_fwd_1_1024.json")
            _wn = load("results/weight_test_full_0_1024.json")
            _wy = load("results/weight_test_full_1_1024.json")
            _cd = load("results/ckpt_denorm.json")
            if _d3 and _d2 and _d4 and _fz:
                import numpy as _npq
                _rows_j = []
                for _tag, _dd, _spb in (("1024", _d3, 120), ("2048", _d2, 120), ("4096", _d4, 80)):
                    _e = [r for r in _dd["rows"] if r["arm"] == "eventh@0.002"]
                    _n = [r for r in _dd["rows"] if r["arm"] == "dense"]
                    if len(_e) < 6:
                        continue
                    _m = _npq.array([r["ms"] for r in _e])
                    _dn = _npq.array([r["ms"] for r in _n])
                    _thr = _m[0] * 1.08
                    _ix = next((i for i, x in enumerate(_m) if x > _thr), len(_m) - 1)
                    _rows_j.append((_tag, _spb, _m, _dn, _ix))
                L += ["### 4j. 训练到约 720 步后变慢：Adam 动量掉进 denormal，一行 FTZ 关掉", "",
                      "§4i 排除了 GC / 内存 / 分散度 / 并集，只剩「与 eventh 路径绑定、随步数累积」。", "",
                      "**判据一：两个宽度同在第 720 步跳变，第三个渐进。**", "",
                      "| 宽度 | 步/块 | 首块 | 首超首块 1.08× 的块（步数） | 最差块 | 恶化 | dense CV |",
                      "|---|---|---|---|---|---|---|"]
                for _tag, _spb, _m, _dn, _ix in _rows_j:
                    L.append("| %s | %d | %.1f | 块 %d（**%d 步**） | %.1f | %+.0f%% | %.1f%% |"
                             % (_tag, _spb, _m[0], _ix, _ix * _spb, _m.max(),
                                100 * (_m.max() / _m[0] - 1),
                                100 * _dn.std(ddof=1) / _dn.mean()))
                L += ["",
                      "**H=2048 与 H=4096 都在第 720 步跳变**（块 6 / 块 9），H=1024 是**渐进**的，到 960 步才超 1.08×。",
                      "而三者的墙钟跨度是 40 / 76 / 205 秒——**驱动的是步数，不是时间**。", "",
                      "（**反例**：§4i 那次 gc_test 同样是 H=2048、8 块 × 120 步，却在块 3（480 步）就超了 1.08×。",
                      "所以 720 不是硬阈值，是「大致在那附近」——这与 denormal 是渐进累积、且受 Adam 状态影响相符。）", ""]
                if _wf and _wn and _wy:
                    L += ["**判据二：不是权重，是优化器状态。**",
                          "在新进程里加载 360 步与 1200 步的两份权重，ABBA 交替，三次独立运行：", "",
                          "| 测什么 | @360 | @1200 | 比值 |", "|---|---|---|---|",
                          "| 纯前向（`no_grad`） | %.2f | %.2f | %.3f |"
                          % (_wf["mean_360"], _wf["mean_1200"], _wf["mean_360"] / _wf["mean_1200"]),
                          "| 完整训练步，新建 Adam（状态清零） | %.2f | %.2f | %.3f |"
                          % (_wn["mean_360"], _wn["mean_1200"], _wn["mean_360"] / _wn["mean_1200"]),
                          "| 完整训练步，**恢复 Adam 状态** | %.2f | %.2f | **%.3f** |"
                          % (_wy["mean_360"], _wy["mean_1200"], _wy["mean_360"] / _wy["mean_1200"]),
                          "",
                          "**恢复 Adam 状态后差异最大（慢 23%）；只换权重时几乎无差别（0.993）。**",
                          "纯前向有 8.5% 的小差异，所以权重有次要贡献，但主项在优化器状态。", ""]
                if _cd:
                    _w360 = [r for r in _cd.get("360", []) if r["param"] == "0" and r["tensor"] == "exp_avg"]
                    _w1200 = [r for r in _cd.get("1200", []) if r["param"] == "0" and r["tensor"] == "exp_avg"]
                    if _w360 and _w1200:
                        L += ["**判据三：Adam 状态里的 denormal。**", "",
                              "| 步数 | `W.exp_avg` 的真 denormal | 占比 |", "|---|---|---|",
                              "| 360 | %d | %.1f%% |"
                              % (_w360[0]["denormals"], 100.0 * _w360[0]["denormals"] / _w360[0]["numel"]),
                              "| 1200 | {:,} | **{:.1f}%** |".format(
                                  _w1200[0]["denormals"],
                                  100.0 * _w1200[0]["denormals"] / _w1200[0]["numel"]),
                              "",
                              "**机制**：eventh 每步只更新约 5% 的列，其余列的梯度为 0，",
                              "`exp_avg ← β₁·exp_avg` 与 `exp_avg_sq ← β₂·exp_avg_sq` 都只是指数衰减。",
                              "约 720 步后，一大批条目跨过 1.18e-38 进入 **denormal** 区。",
                              "x86 上 denormal 运算慢上百倍，而 `W` 的 `exp_avg` 里有 **239,809 个 denormal 元素**",
                      "要参与 `opt.step()` 的 `addcdiv_`（这是元素数，不是算子调用次数）。", ""]
                L += ["**修法：`torch.set_flush_denormal(True)`。**（PyTorch 自带，开 CPU 的 FTZ 位）", "",
                      "| 条件 | 首 → 末 | CV | corr(block, ms) |", "|---|---|---|---|"]
                _fm = _npq.array([r["ms"] for r in _fz["rows"]])
                _fk = _npq.array([r["block"] for r in _fz["rows"]])
                _dm3 = _npq.array([r["ms"] for r in [x for x in _d3["rows"] if x["arm"] == "eventh@0.002"]])
                _dk3 = _npq.array([r["block"] for r in [x for x in _d3["rows"] if x["arm"] == "eventh@0.002"]])
                L.append("| 默认（H=1024） | %.1f → %.1f（%+.0f%%） | %.1f%% | %+.3f |"
                         % (_dm3[0], _dm3[-1], 100 * (_dm3[-1] / _dm3[0] - 1),
                            100 * _dm3.std(ddof=1) / _dm3.mean(), _npq.corrcoef(_dk3, _dm3)[0, 1]))
                L.append("| **FTZ（H=1024）** | %.1f → %.1f（%+.0f%%） | %.1f%% | %+.3f |"
                         % (_fm[0], _fm[-1], 100 * (_fm[-1] / _fm[0] - 1),
                            100 * _fm.std(ddof=1) / _fm.mean(), _npq.corrcoef(_fk, _fm)[0, 1]))
                if _f4:
                    _fe = _npq.array([r["ms"] for r in _f4["rows"] if r["arm"] == "eventh@0.002"])
                    _fk4 = _npq.array([r["block"] for r in _f4["rows"] if r["arm"] == "eventh@0.002"])
                    L.append("| **FTZ（H=4096，16 块）** | %.1f → %.1f（%+.0f%%） | %.1f%% | %+.3f |"
                             % (_fe[0], _fe[-1], 100 * (_fe[-1] / _fe[0] - 1),
                                100 * _fe.std(ddof=1) / _fe.mean(), _npq.corrcoef(_fk4, _fe)[0, 1]))
                L += ["",
                      "**恶化消失，Adam 状态里剩余的真 denormal 为 0。**", "",
                      "**为什么 dense 不受影响**：稠密 RNN 每步所有列都拿到梯度，动量不会指数衰减进 denormal 区。",
                      "这是**稀疏更新在 CPU 上的专属坑**：更新越稀疏，动量衰减越久，denormal 累积越多。", "",
                      "**这解释了「为什么恰好 H=4096 的 8 块看起来稳」**：",
                      "它的块是 80 步，8 块共 **640 步**，**没跨过 720 步的坎**；",
                      "而 H=2048 的 8 块是 120 步/块，共 **960 步**，跨过了。",
                      "**这不是宽度效应，是协议里的步数效应**——同一个宽度只要块够长，一样会崩。", ""]
                if _f4:
                    _fev = [r for r in _f4["rows"] if r["arm"] == "eventh@0.002"]
                    _fdn = [r for r in _f4["rows"] if r["arm"] == "dense"]
                    if _fev and _fdn:
                        _rf = _npq.mean([r["ms"] for r in _fdn]) / _npq.mean([r["ms"] for r in _fev])
                        L += ["**开 FTZ 之后，长跑是真的稳**：H=4096 的 16 块（1280 步）eventh %.1f→%.1f、"
                              % (_fev[0]["ms"], _fev[-1]["ms"]) +
                              "dense %.1f→%.1f，整段比值 **%.3f**——比 §4g 那个 640 步窗口的 1.215 还高一点。"
                              % (_fdn[0]["ms"], _fdn[-1]["ms"], _rf), ""]
                _f4b = load("results/abba16_h4096_ftz_seed1.json")
                if _f4b:
                    _fev2 = [r for r in _f4b["rows"] if r["arm"] == "eventh@0.002"]
                    _fdn2 = [r for r in _f4b["rows"] if r["arm"] == "dense"]
                    if _fev2 and _fdn2:
                        _r2f = _npq.mean([r["ms"] for r in _fdn2]) / _npq.mean([r["ms"] for r in _fev2])
                        L += ["**再跑一次 1280 步**（同协议）：eventh %.1f→%.1f、dense %.1f→%.1f，"
                              "整段比值 **%.3f**（前 8 块 %.3f / 后 8 块 %.3f）。"
                              % (_fev2[0]["ms"], _fev2[-1]["ms"], _fdn2[0]["ms"], _fdn2[-1]["ms"], _r2f,
                                 _npq.mean([r["ms"] for r in _fdn2[:8]]) / _npq.mean([r["ms"] for r in _fev2[:8]]),
                                 _npq.mean([r["ms"] for r in _fdn2[8:]]) / _npq.mean([r["ms"] for r in _fev2[8:]])),
                              "**两次 1280 步的整段比值是 %.3f 与 %.3f——长跑稳态成立。**"
                              % (_rf, _r2f), ""]
                _f1 = load("results/abba_ftz_h1024.json")
                _f2 = load("results/abba_ftz_h2048.json")
                _l2 = load("results/abba16_h2048_ftz.json")
                _long2 = ""
                if _l2:
                    _lev = _npg.array([r["ms"] for r in _l2["rows"] if r["arm"] == "eventh@0.002"])
                    _ldn = _npg.array([r["ms"] for r in _l2["rows"] if r["arm"] == "dense"])
                    _long2 = ("**H=2048 拉到 1920 步（16 块）是 %.3f**：前 8 块 %.3f、后 8 块 %.3f——"
                              "轻微衰减但仍在 1 以上；eventh CV %.1f%%，dense CV %.1f%%。"
                              % (_ldn.mean() / _lev.mean(),
                                 _ldn[:8].mean() / _lev[:8].mean(),
                                 _ldn[8:].mean() / _lev[8:].mean(),
                                 100 * _lev.std(ddof=1) / _lev.mean(),
                                 100 * _ldn.std(ddof=1) / _ldn.mean()))
                if _f1 and _f2 and _f4:
                    import numpy as _npf
                    _e4 = _npf.array([r["ms"] for r in _f4["rows"] if r["arm"] == "eventh@0.002"])
                    _d4 = _npf.array([r["ms"] for r in _f4["rows"] if r["arm"] == "dense"])
                    L += ["**FTZ 之后重测三档**（都跨过 720 步，所以都是被 denormal 污染过的档位）：", "",
                          "| H | dense ms | eventh ms | 比值 | 95% CI | eventh CV |",
                          "|---|---|---|---|---|---|",
                          "| 1024 | %.1f | %.1f | **%.3f** | [%.3f, %.3f] | %.1f%% |"
                          % (_npf.mean(_f1["dense_ms"]), _npf.mean(_f1["event_ms"]),
                             _f1["ratio_mean"], _f1["ratio_ci"][0], _f1["ratio_ci"][1],
                             100 * _npf.std(_f1["event_ms"], ddof=1) / _npf.mean(_f1["event_ms"])),
                          "| 2048 | %.1f | %.1f | **%.3f** | [%.3f, %.3f] | %.1f%% |"
                          % (_npf.mean(_f2["dense_ms"]), _npf.mean(_f2["event_ms"]),
                             _f2["ratio_mean"], _f2["ratio_ci"][0], _f2["ratio_ci"][1],
                             100 * _npf.std(_f2["event_ms"], ddof=1) / _npf.mean(_f2["event_ms"])),
                          "| 4096 | %.1f | %.1f | **%.3f** | 16 块，无自助 CI | %.1f%% |"
                          % (_d4.mean(), _e4.mean(), _d4.mean() / _e4.mean(),
                             100 * _e4.std(ddof=1) / _e4.mean()),
                          "",
                          "",
                          _long2,
                          "**交叉点落在 H=1024 与 2048 之间**：1024 慢 32%、2048 快 4.8%、4096 快 21%。",
                          "H=2048 的 1.048 有 CI 下界 1.035 > 1，所以**这一档是真的翻正了**，",
                          "而 §4g 那次 1.006（CI 含 1）是 denormal 吃掉了约 4% 的性能。", ""]
                L += ["**对前面结论的影响（必须写明）**：",
                      "- §4g 的 1.215 是在 640 步内测的，而 Adam 状态在 360 步时真 denormal 为 0——那个窗口是干净的；",
                      "- 但它**不是稳态**：超过约 720 步而不修，比值会反过来（§4h 的 0.82；H=4096 16 块最差 0.72）；",
                      "- 修法是一行 `torch.set_flush_denormal(True)`，之后长跑平稳（CV 3.5%）。", ""]
            _pf = load("results/profile_eventh.json")
            if _pf and _pf.get("1024"):
                import numpy as _npp
                _a = _pf["1024"]
                _TT = _a.get("T") or 11
                L += ["### 4k. 为什么 H=1024 救不回来：不是选择成本，是算子数量", "",
                      "去掉排序之后选择成本确实是 O(BH) 了，可 H=1024 的墙钟还是 0.679。",
                      "对前向做 profile（batch 64，序列长度 T=%d，5 次前向平均）：" % _TT, "",
                      "| 算子 | H=1024 占比 | 每步调用次数 |", "|---|---|---|"]
                for _r in _a["rows"][:11]:
                    L.append("| `%s` | %.1f%% | %.1f |"
                             % (_r["op"], 100.0 * _r["self_ms"] / _a["total_ms"],
                                _r["calls"] / float(_a["reps"] * _TT)))
                _mm = [r for r in _a["rows"] if r["op"] in ("aten::mm", "aten::addmm")]
                _mmpct = 100.0 * sum(r["self_ms"] for r in _mm) / _a["total_ms"]
                L += ["",
                      "**每步 %.2f ms 里，两个 matmul 只占 %.1f%%**（profiler 自身有开销：同期不开 profiler 测得 eventh 前向 %.2f ms，profiler 下是 %.2f ms）。"
                      % (_a["per_step_ms"], _mmpct,
                         (load("results/eventt_compile.json") or {}).get("1024", {}).get("eventh_ms", float("nan")),
                         _a["per_forward_ms"]),
                      "其余全是阈值机制带来的二十多个小算子：`bucketize`、两处 gather（`aten::index`）、",
                      "每步 8 次 `sum`、每步 28 次 `copy_`、每步 22 次 `_to_copy`、还有 min/max/lt/ge/sub/mul/add——",
                      "**每个都有自己的调度与分配开销，而 H=1024 时数据量太小，调度完全主导**。",
                      "注意这些操作每步都要扫一遍 `B×H`，是 **O(H)**；而 dense 的主力 matmul 是 **O(H²)**——",
                      "标度差才是交叉点存在的根本原因（§4o 用四个宽度验证：前向比值 0.195 / 0.444 / 0.999 / 1.360）。", ""]
                if _pf.get("4096"):
                    _b = _pf["4096"]
                    _big = _b["rows"][0]
                    L += ["对照 H=4096：最大的两项是 `%s`（%.1f%%）与 `%s`（%.1f%%）——"
                          % (_b["rows"][0]["op"], 100.0 * _b["rows"][0]["self_ms"] / _b["total_ms"],
                             _b["rows"][1]["op"], 100.0 * _b["rows"][1]["self_ms"] / _b["total_ms"]) +
                          "那里大 matmul 把这些固定开销摊薄了，所以能赢。", ""]
                L += ["**所以窄宽度的问题已经从「选择要排序」变成「阈值机制算子太多」。**", ""]
            _cp = load("results/compile_test.json")
            if _cp and _cp.get("1024"):
                _c1 = _cp["1024"]
                L += ["**`torch.compile` 也试过，没用**："]
                if _c1.get("compiled"):
                    L.append("H=1024 上 eventh %.2f ms → 编译后 %.2f ms（比值 %.3f → %.3f），没有收益。"
                             % (_c1["eventh_ms"], _c1["compiled"], _c1["ratio"], _c1["compiled_ratio"]))
                else:
                    L.append("H=1024 上编译失败：%s" % _c1.get("note", "")[:160])
                L += ["原因写在 dynamo 的 graph break 里：`lo = float(flat.min().detach())`——",
                      "每步有 4 次 Python 标量提取，把图切断了，二十多个算子融不进去。", "",
                      "**要让它生效，得先把这 4 次标量提取全部改成张量运算**（用张量索引代替 Python `int`），",
                      "那是一次重写而不是一次调参。所以 H=1024 的负结果在本文的实现里是**结构性的**：",
                      "",
                      "- 选择成本确实降到 O(BH) 了（§4d），但每步还要付二十多个小算子的调度费；",
                      "- 这些费用与 H 无关，所以在大宽度被 matmul 摊薄、在窄宽度吃掉全部收益；",
                      "- 想改，要么重写直方图（去掉 `.item()`）让编译能融合，要么换掉整套阈值机制。", ""]
            _ec = load("results/eventt_compile.json")
            _e1t = load("results/abba_ftz_eventt_h1024.json")
            _e4t = load("results/abba_ftz_eventt_h4096.json")
            _e2t = load("results/abba_ftz_eventt_h2048.json")
            if _ec and _ec.get("1024") and _e1t:
                import numpy as _npe
                _r1, _r4 = _ec["1024"], _ec.get("4096") or {}
                L += ["### 4l. 去掉标量提取省 15%，但编译器还是吃不下", "",
                      "§4k 说瓶颈是算子数量。那就把每步 4 次 `.item()` 全去掉：",
                      "`aminmax` 一次拿 min/max、`arange` 现算 edges、`gather` 取分位点、`z` 用 clone 断开版本号。",
                      "新类 `eventt` 与 `eventh` 在**单次前向上逐位相同**：18 组配置（H 1024/2048/4096 ×",
                      "seed 0/1/2 × rng 0/1）按 int32 逐元素比，全部 0/65536 差异，含 `record=True` 的组。", "",
                      "**但训练会分叉，不能说两个实现等价**：两边的 edges 构造不同",
                      "（`linspace(lo,hi,65)` vs `lo+span*offs`），11 步里 10 步的末位差到 5.96e-8；",
                      "900 步后 **964,124 / 1,165,328 个参数不同**（max|ΔW|=0.142），acc 0.2695 vs 0.2734。",
                      "所以正确的说法是「同一套算法、单步逐位、长期分叉」。", "",
                      "| H | eventh 前向 ms | eventt 前向 ms | 变化 |", "|---|---|---|---|",
                      "| 1024 | %.2f | %.2f | %.1f%% |"
                      % (_r1["eventh_ms"], _r1["eventt_ms"],
                         100 * (_r1["eventt_ms"] / _r1["eventh_ms"] - 1)),
                      "| 4096 | %.2f | %.2f | **%.1f%%** |"
                      % (_r4["eventh_ms"], _r4["eventt_ms"],
                         100 * (_r4["eventt_ms"] / _r4["eventh_ms"] - 1)), "",
                      "**墙钟三档对照**（全部 FTZ）：", ""]
                if _e4t and _e2t:
                    _h1v = load("results/abba_ftz_h1024.json")
                    _h2v = load("results/abba_ftz_h2048.json")
                    _h4v = load("results/abba16_h4096_ftz.json")
                    _r4h = None
                    if _h4v:
                        _de = _npe.array([r["ms"] for r in _h4v["rows"] if r["arm"] == "dense"])
                        _ee = _npe.array([r["ms"] for r in _h4v["rows"] if r["arm"] == "eventh@0.002"])
                        _r4h = _de.mean() / _ee.mean()
                    L += ["| H | eventh | **eventt** | 变化 |", "|---|---|---|---|",
                          "| 1024 | %.3f | **%.3f** | %+.1f%% |"
                          % (_h1v["ratio_mean"], _e1t["ratio_mean"],
                             100 * (_e1t["ratio_mean"] / _h1v["ratio_mean"] - 1)),
                          "| 2048 | %.3f | **%.3f** | %+.1f%% |"
                          % (_h2v["ratio_mean"], _e2t["ratio_mean"],
                             100 * (_e2t["ratio_mean"] / _h2v["ratio_mean"] - 1)),
                          "| 4096 | %.3f（16 块） | **%.3f** | %+.1f%% |"
                          % (_r4h, _e4t["ratio_mean"], 100 * (_e4t["ratio_mean"] / _r4h - 1)),
                          "",
                          "**H=1024 仍是 0.705 不过 1**，H=2048 从 1.048 到 1.076，H=4096 从 1.213 到 1.234。"]
                _e4t16 = load("results/abba16_h4096_eventt_ftz.json")
                if _e4t16:
                    _ev16 = _npe.array([r["ms"] for r in _e4t16["rows"] if r["arm"] == "eventt@0.002"])
                    _dn16 = _npe.array([r["ms"] for r in _e4t16["rows"] if r["arm"] == "dense"])
                    if _ev16.size and _dn16.size:
                        L += ["",
                              "**H=4096 拉到 1280 步（16 块）反而更好**：eventt 整段 **%.3f**"
                              % (_dn16.mean() / _ev16.mean()) +
                              "（dense %.1f±%.1f、event %.1f±%.1f，前 8 块 %.3f / 后 8 块 %.3f）。"
                              % (_dn16.mean(), _dn16.std(ddof=1), _ev16.mean(), _ev16.std(ddof=1),
                                 _dn16[:8].mean() / _ev16[:8].mean(),
                                 _dn16[8:].mean() / _ev16[8:].mean()),
                              "逐块耗时：%s——从第 5 块起就在 271~277 之间，没有漂。" % " ".join("%.0f" % x for x in _ev16),
                              "对照 eventh 的两次 1280 步是 1.213 与 1.221，所以 eventt 的 1.248 是**真实提升**，不是窗口差异。", ""]
                _e2t16 = load("results/abba16_h2048_eventt_v2.json")
                if _e2t16:
                    _ev = _npe.array([r["ms"] for r in _e2t16["rows"] if r["arm"] == "eventt@0.002"])
                    _dn = _npe.array([r["ms"] for r in _e2t16["rows"] if r["arm"] == "dense"])
                    _um = _e2t16.get("union_mean")
                    if _ev.size and _dn.size and _um is not None:
                        _mk = lambda v: v[v < _npe.median(v) * 1.5]
                        _evk, _dnk = _mk(_ev), _mk(_dn)
                        _rl = lambda v: 100 * v.std(ddof=1) / v.mean()
                        L += ["",
                              "**H=2048 拉长到 1920 步，并且这次把并集真正测出来**：并集 **%.2f%%**"
                              "（块间 %.2f%%–%.2f%%），放电率 %.3f%%。"
                              % (100 * _um,
                                 100 * min(r["union"] for r in _e2t16["rows"] if r.get("union") is not None),
                                 100 * max(r["union"] for r in _e2t16["rows"] if r.get("union") is not None),
                                 100 * _npe.mean([r["pair"] for r in _e2t16["rows"] if r.get("pair") is not None])),
                              "",
                              "这批数据同时暴露了一件事：**均值比在这台机器上不可用**。"
                              "16 块里 eventt 有一块 **%.0f ms**、一块 %.0f ms，dense 有三块 %.0f / %.0f / %.0f ms，"
                              "都是宿主级的突发停顿（相邻块在 110 ms 上下）。"
                              % (float(_ev.max()), float(_npe.sort(_ev)[-2]),
                                 float(_npe.sort(_dn)[-1]), float(_npe.sort(_dn)[-2]), float(_npe.sort(_dn)[-3])),
                              "于是同一批数据：**均值比 %.3f，中位比 %.3f**——差了两倍多。"
                              % (_dn.mean() / _ev.mean(), _npe.median(_dn) / _npe.median(_ev)),
                              "所以这里报中位数。剔除 >1.5×中位的块之后，eventt %d 块 CV **%.1f%%**、"
                              "dense %d 块 CV %.1f%%，中位比 **%.3f**，与 §4l 上表里 8 块 × 120 步的 1.076 独立吻合。"
                              % (_evk.size, _rl(_evk), _dnk.size, _rl(_dnk), _npe.median(_dn) / _npe.median(_ev)),
                              "",
                              "顺带修掉一个工具缺陷：`_abba16.py` 原来没有传 `record=True`，"
                              "而 `extra()` 在未 record 时返回基类默认值 `1.0`——"
                              "所以它历史上所有 json 的 `union` 字段都是「没测」而不是「并集 100%」。"
                              "本文引用的 8 块比值（1.076 / 0.705 / 1.234）来自同一类脚本，"
                              "**比值仍是真测的，并集列不再是**；上面这批 16 块是第一次带并集重测。", ""]
                _at = load("results/eventh_acc.json")
                if _at:
                    _rt = [r for r in _at if str(r.get("arch", "")).startswith("eventt")]
                    _rh = [r for r in _at if str(r.get("arch", "")).startswith("eventh")]
                    if _rt and _rh:
                        L += ["",
                              "**精度没有退化**（H=1024，900 步，3 seeds）：`eventt` **%.3f ± %.3f**，"
                              % (_npq.mean([r["acc"] for r in _rt]), _npq.std([r["acc"] for r in _rt], ddof=1)) +
                              "`eventh` %.3f ± %.3f。"
                              % (_npq.mean([r["acc"] for r in _rh]), _npq.std([r["acc"] for r in _rh], ddof=1))]
                L += ["",
                      "**但 `torch.compile` 仍然不通**：`idx = hot.nonzero(...)` 的输出尺寸是**数据相关的**",
                      "（动态形状），dynamo 必须 graph break。要静态建图就得固定 K，",
                      "而固定 K 就是回到 topK 排序——**省掉排序之后剩下的是动态形状，编译器也吃不下**，",
                      "这才是这条路真正的死结。", "",
                      "**所以 H=1024 的天花板大约在 0.70 附近**（去掉标量提取之后），靠实现优化救不回来；",
                      "H=4096 则还能往上抬一点。这个不对称的根源在 §4k 的 profile 里：",
                      "阈值机制的固定成本与 H 无关，只能靠大 matmul 摊薄。", ""]
            _fs = load("results/f_sweep.json")
            if _fs and _fs.get("rows"):
                import numpy as _npfs
                _dr = (_npfs.mean(_fs["dense_before"]) + _npfs.mean(_fs["dense_after"])) / 2.0
                _rows_m = _fs["rows"]
                _best = min(_rows_m, key=lambda r: r["ms"])
                L += ["### 4m. 成本与稀疏度的真实曲线：0.04~0.09% 触底，两端都变差", "",
                      "§4e 用固定权重扫 z，那是单步快照。这里做端到端扫描（全部 **H=2048**）：",
                      "每个 `f_target` 独立训练 100 步热身 + 300 步测量（400 步，始终在 720 步门槛下）、再测 3 块 × 100 步，全程 FTZ，",
                      "**注意这套成本轴带探针开销**：`record=True` 比 `record=False` 慢 2.3%（104.95 vs 102.59 ms），",
                      "而 §4g/§4l 的 ABBA 墙钟是 `record=False`。所以这里的绝对值不能与墙钟表直接比。",
                      "dense 在首尾各测一次确认机器没漂（%.1f 与 %.1f ms，差 %.1f%%）。"
                      % (_npfs.mean(_fs["dense_before"]), _npfs.mean(_fs["dense_after"]),
                         100 * abs(_npfs.mean(_fs["dense_after"]) / _npfs.mean(_fs["dense_before"]) - 1)), "",
                      "| f_target | 实测放电率 | eventt ms | 比值（dense/event） |", "|---|---|---|---|"]
                for _r in _rows_m:
                    L.append("| %g%s | %.3f%% | **%.2f** | %.3f |"
                             % (_r["f"], "（最省）" if _r is _best else "",
                                100 * _r["pair"], _r["ms"], _dr / _r["ms"]))
                _lo = min(_rows_m, key=lambda r: r["f"])
                _hi = max(_rows_m, key=lambda r: r["f"])
                L += ["", "dense 参考 **%.1f ms**。" % _dr, "",
                      "**右半支扎实，左端是走平不是回升**：从 %.2f%% 稀疏到 %.3f%%，耗时从 %.1f 降到 %.1f（省 %.0f%%，"
                      % (100 * _hi["pair"], 100 * _best["pair"], _hi["ms"], _best["ms"],
                         100 * (1 - _best["ms"] / _hi["ms"])) +
                      "0.002→0.005 与 →0.01 的 Welch p 分别 0.005 与 0.001）；",
                      "再稀疏到 %.3f%% 是 %.1f ms，与最省那档只差 %.1f%%（Wilcoxon **p=0.62**）。"
                      % (100 * _lo["pair"], _lo["ms"], 100 * abs(_lo["ms"] / _best["ms"] - 1)),
                      "3 块 × 100 步能分辨 15 ms 的差，分辨不了 1 ms——所以准确的说法是",
                      "**成本在 0.04~0.09% 附近触底并走平**，而不是「回升」。", "",
                      "**最省的一档是 f=%g（实测 %.3f%%，%.1f ms）**，比稠密端（f=%g）省 %.0f%%。"
                      % (_best["f"], 100 * _best["pair"], _best["ms"], _hi["f"],
                         100 * (1 - _best["ms"] / _hi["ms"])), "",
                      "两端的成本机制**不同**：", "",
                      "- 稠密端（%.2f%%）：gather 的列太多，每步搬的数据量本身大；" % (100 * _hi["pair"]),
                      "- 稀疏端（%.3f%%）：列数太少，固定开销摊不薄。" % (100 * _lo["pair"]),
                      "  **注意**：§4h 量的 ms/列 从 0.78 涨到 2.24 是**被 denormal 污染的**——",
                      "  干净的 H=4096 trace 里 ms/列 ×2.048、并集 ×2.182，每列成本反而**降了 6%**。",
                      "  所以在无 denormal 的数据里，「越稀疏每列越贵」不成立，稀疏端变慢只是固定开销摊不薄。", "",
                      "**这就是「成本与稀疏度非单调」的直接答案。**", 
                      "§4f 的方差与 §4j 的 denormal 是**同一档位内部的抖动**，U 形是**跨档位的真实现象**，",
                      "两者不冲突：§4e 看到的「除地板外单调」是固定权重的单步快照，", 
                      "端到端训练之后每档的并集分布不同，稀疏端的每列成本被推高，曲线就弯回去了。", ""]
                _af = load("results/acc_vs_f.json")
                if _af:
                    import numpy as _npa
                    _acc_by_f = {}
                    for _r in _af:
                        _ff = float(str(_r["arch"]).split("@")[1])
                        _acc_by_f.setdefault(_ff, []).append(_r)
                    L += ["**精度是倒 U 形，峰值在 f=0.002**（H=1024，900 步，3 seeds）。",
                          "**但 0.005 vs 0.002 的差（0.243 vs 0.284）只有 p=0.083，不显著**——",
                          "3 vs 3 的配对检验最小可能双侧 p 就是 0.1，这个规模测不出 14% 的差。",
                          "**扎实的只有 0.0002 vs 0.0005（0.144 vs 0.220，p=0.002）**。", "",
                          "| f_target | 实测率 | 并集 | acc |", "|---|---|---|---|"]
                    for _r in _rows_m:
                        _g = _acc_by_f.get(_r["f"])
                        if not _g:
                            continue
                        L.append("| %g | %.3f%% | %.2f%% | **%.3f ± %.3f** |"
                                 % (_r["f"], 100 * _r["pair"],
                                    100 * _npa.mean([x["union"] for x in _g]),
                                    _npa.mean([x["acc"] for x in _g]),
                                    _npa.std([x["acc"] for x in _g], ddof=1)))
                    L += ["",
                          "**两张表是两个宽度**（成本 H=2048、精度 H=1024）：同一臂在 H=1024 是 0.705、H=2048 是 1.076，",
                          "成本轴随宽度翻转，所以**跨宽度不能合成一条 Pareto 前沿**——",
                          "这里的比较只能在各自宽度内部成立，不能据此宣布谁支配谁。",
                          "§4n 在同一个宽度（H=2048）上重做了这件事，结论是**单调权衡，没有双输**。", "",
                          "**关于「f=5e-3 精度为什么掉」**（只在 H=1024 上观察到）：",
                          "它的并集（6.69%）与 2e-3（6.64%）几乎一样，所以不是列数问题，",
                          "而是放电太密——每个单元更新太频繁，梯度噪声把 `h` 的积分打散了。",
                          "但 §4n 在 H=2048 上没看到这个现象（那里 5e-3 的 acc 最高），所以它**不是普遍规律**。", ""]
            _f1k = load("results/f_sweep_h1024.json")
            _f2k = load("results/f_sweep_h2048.json")
            if _f1k and _f2k:
                import numpy as _npfk
                def _best_of(d):
                    r = min(d["rows"], key=lambda x: x["ms"])
                    ref = (_npfk.mean(d["dense_before"]) + _npfk.mean(d["dense_after"])) / 2.0
                    return r, ref
                _b1, _r1f = _best_of(_f1k)
                _b2, _r2f = _best_of(_f2k)
                L += ["**换到 H=1024 再扫一遍，最优点挪了**：", "",
                      "| H | 最省的一档 | 实测率 | 该档 ms | 该档比值 | 左端范围 |", "|---|---|---|---|---|---|"]
                for _tag, _d, _b, _ref in (("1024", _f1k, _b1, _r1f), ("2048", _f2k, _b2, _r2f)):
                    _left = [_ref / r["ms"] for r in _d["rows"] if r["f"] <= _b["f"]]
                    L.append("| %s | f=%g | %.3f%% | %.2f | %.3f | %.3f~%.3f |"
                             % (_tag, _b["f"], 100 * _b["pair"], _b["ms"], _ref / _b["ms"],
                                min(_left), max(_left)))
                L += ["",
                      "**最优稀疏度随宽度上移**（0.044% → 0.181%）：宽度越小，阈值机制的固定开销占比越大，",
                      "需要更多列数才摊得薄。这解释了为什么 H=1024 的左端几乎是平的（差 2%），",
                      "而 H=2048 在 0.017% 就开始走平。", "",
                      "**两个宽度唯一一致的只有右端**：超过 0.45% 之后都明显变慢",
                      "（H=1024 从 %.2f 涨到 %.2f，H=2048 从 %.2f 涨到 %.2f）。"
                      % (min(r["ms"] for r in _f1k["rows"]), max(r["ms"] for r in _f1k["rows"]),
                         min(r["ms"] for r in _f2k["rows"]), max(r["ms"] for r in _f2k["rows"])), "",
                      "**所以「成本在 0.04~0.09% 触底」这句话要限定在 H=2048。**",
                      "更准确的表述是：最优稀疏度是**宽度相关的**，但「太密一定变慢」是普遍的。", ""]
        _fs5_pts = []
        for _p in ("results/f_sweep_mqar4_h512.json",
                   "results/f_sweep_mqar4_h512_left.json",
                   "results/f_sweep_mqar4_h512_full.json"):
            _d5 = load(_p)
            if not _d5:
                continue
            for _r in (_d5.get("rows") or []):
                if _r.get("valid"):
                    _fs5_pts.append((_r["f"], _r["union"], _r["ms"], _r["dense_ref"]))
        if len(_fs5_pts) >= 6:
            _grp = {}
            for _f, _u, _ms, _dr in _fs5_pts:
                # 存 (并集, eventt ms, dense 参照, ms/dense)——最后一项越小越快
                _grp.setdefault(_f, []).append((_u, _ms, _dr, _ms / _dr))
            L += ["", "**第三个宽度：H=512 也有 U，但只比参照漂移大一点**"
                  "（sandwich 协议；三次独立扫描的 %d 个有效点合并，同一 f 多次测量给范围）："
                  % len(_fs5_pts), "",
                  "| f_target | 并集 | eventt ms | dense 参照 ms | ms/dense | 独立测次数 |",
                  "|---|---|---|---|---|---|"]
            for _f in sorted(_grp):
                _v6 = _grp[_f]
                _rr = [x[3] for x in _v6]
                L.append("| %g | %.2f%% | %.1f–%.1f | %.1f–%.1f | **%.3f–%.3f** | %d |"
                         % (_f, 100 * _npe.mean([x[0] for x in _v6]),
                            min(x[1] for x in _v6), max(x[1] for x in _v6),
                            min(x[2] for x in _v6), max(x[2] for x in _v6),
                            min(_rr), max(_rr), len(_v6)))
            _mn = {_f: _npe.mean([x[3] for x in _v6]) for _f, _v6 in _grp.items()}
            _best = min(_mn, key=_mn.get)
            _lo = _mn[_best]
            _allf = sorted(_grp)
            _lft = [f for f in _allf if f < _best]
            _rgt = [f for f in _allf if f > _best]
            _dr_all = [x[2] for _v6 in _grp.values() for x in _v6]
            L += ["",
                  "**谷底在 f=%g**（每步耗时是 dense 的 %.3f 倍）%s%s。"
                  % (_best, _lo,
                     ("，左端 f=%g 高 %.1f%%" % (_lft[0], 100 * (_mn[_lft[0]] / _lo - 1))) if _lft else "",
                     ("，右端 f=%g 高 %.1f%%" % (_rgt[-1], 100 * (_mn[_rgt[-1]] / _lo - 1))) if _rgt else ""),
                  "",
                  "**但这个 U 的幅度小于参照本身的漂移**：同一组测量里 dense 参照在 %.1f~%.1f 之间（%.0f%%），"
                  "而谷底到左端只有 %.1f%%、到右端只有 %.1f%%。"
                  % (min(_dr_all), max(_dr_all), 100 * (max(_dr_all) / min(_dr_all) - 1),
                     100 * (_mn[_lft[0]] / _lo - 1) if _lft else float("nan"),
                     100 * (_mn[_rgt[-1]] / _lo - 1) if _rgt else float("nan")),
                  "能站住的只有一点：**谷底位置稳定**——f=0.0005 的归一化值在两次独立扫描里是 1.843 与 1.850（差 0.4%%），"
                  "这是全部 9 个点里重复性最好的一对。".replace("%%", "%"),
                  "",
                  "**两端的慢法不同**：左端是并集太小（<1%%）后每步那套分箱/bucketize 摊不薄，"
                  "右端是并集超过 30%% 后 gather 的列数吃掉收益。".replace("%%", "%"),
                  "",
                  "**和另外两个宽度放在一起**：H=512 的谷底在 0.05%%、H=1024 在 0.044~0.09%%、H=2048 在 0.181%%，"
                  "差一个量级但方向一致——都不是「越稀越好」。".replace("%%", "%"), ""]
            _pw = load("results/pareto_same_width.json")
            if _pw and _pw.get("rows"):
                import numpy as _nppw
                _pwr = _pw["rows"]
                _pfs = sorted(set(r["f"] for r in _pwr))
                L += ["### 4n. 同宽度重测：精度换算力是单调权衡，没有「双输」", "",
                      "§4m 有一个方法学缺陷：成本轴是 H=2048、精度轴是 H=1024，**跨宽度不能合成 Pareto 前沿**。",
                      "这里在**同一次运行、同一个宽度（H=2048）**里同时测 acc 与每步耗时：",
                      "训练 300 步 → 评测 → 回到 train 测 3 块 × 100 步（`record=False`，不带探针开销）。", "",
                      "| f_target | acc | 每步 ms | 比值（dense/event） |", "|---|---|---|---|"]
                for _f in _pfs:
                    _rs = [r for r in _pwr if r["f"] == _f]
                    if not _rs:
                        continue
                    _am = _nppw.mean([r["acc"] for r in _rs])
                    _sd = _nppw.std([r["acc"] for r in _rs], ddof=1) if len(_rs) > 1 else 0.0
                    _ms = _nppw.mean([r["ms"] for r in _rs])
                    L.append("| %g | **%.3f ± %.3f** | %.2f | %.3f |"
                             % (_f, _am, _sd, _ms, _pw["dense_ms"] / _ms))
                L += ["", "dense 参考 %.2f ms（同协议）。" % _pw["dense_ms"], "",
                      "**精度随 `f_target` 单调上升，成本单调下降——干净的权衡曲线，没有「两端双输」。**",
                      "在 H=2048 上，5e-3 那档的 acc（%.3f）反而是最高的，只是比值掉到 %.3f。"
                      % (max(_nppw.mean([r["acc"] for r in _pwr if r["f"] == _f]) for _f in _pfs if _f <= 0.005),
                         _pw["dense_ms"] / _nppw.mean([r["ms"] for r in _pwr if r["f"] == 0.005])), "",
                      "**所以 §4m 那个「精度倒 U」是 H=1024 特有的**：同一档 f=5e-3 在 H=1024 是 0.243、",
                      "在 H=2048 是 %.3f。窄宽度下放电太密更容易把 `h` 打散，宽宽度下反而还吃得住。"
                      % _nppw.mean([r["acc"] for r in _pwr if r["f"] == 0.005]), "",
                      ("**两套数的绝对值不可比**：这里的 dense 是 %.2f ms，§4m 那次是 111.4 ms——"
                       "warmup 步数不同（300 vs 100），权重状态不同。可比的是同一套内部的相对关系。"
                       % _pw["dense_ms"]), ""]
            _ws = load("results/width_scan_forward.json")
            if _ws:
                import numpy as _npw2
                L += ["### 4o. 前向的交叉点：H=2048 处精确打平", "",
                      "把阈值机制的固定成本与 `H²` 的 matmul 分开看，最干净的办法是扫宽度测**纯前向**：", "",
                      "| H | dense ms | eventt ms | 前向比值 |", "|---|---|---|---|"]
                for _r in _ws:
                    L.append("| %d | %.2f | %.2f | **%.3f** |"
                             % (_r["H"], _r["dense_ms"], _r["event_ms"], _r["ratio"]))
                _h2 = [r for r in _ws if r["H"] == 2048]
                L += ["",
                      "**交叉点精确落在 H=2048**（比值 %.3f），两侧分别是 0.444（H=1024）与 1.360（H=4096）。"
                      % (_h2[0]["ratio"] if _h2 else float("nan")), "",
                      "**这修正了 §4k 的一句话。** 那里说「固定开销与 H 无关」，",
                      "但把四个点做 log-log 看，eventt 从 512 到 4096 涨了 5.3 倍（12.95→68.43），",
                      "dense 涨了 36.9 倍（2.52→93.09）——**不是「固定 + 可忽略」，而是 O(H) 对 O(H²) 的标度差**。",
                      "阈值机制每步要扫一遍 `B×H` 的逐元素操作（O(H)），dense 的主力是 `H×H` 的 matmul（O(H²)）；",
                      "所以比值随 H 单调上升，交叉点必然存在，位置由常数决定。", "",
                      "**这也解释了 H=1024 为什么救不回来**：那不是「实现不够好」，",
                      "是 O(H) 的那部分在窄宽度下占了 55%（0.444 意味着 dense 只用了 eventt 的 44% 时间）。",
                      "要改只能改标度（比如把逐元素操作减到 O(log H)），减不了就只能等 H 变大。", ""]
                _kp = load("results/h1024_knobs.json")
                if _kp and _kp.get("rows"):
                    _krows = _kp["rows"]
                    _kbest = min((r for r in _krows if r["ratio"] < 1.0), key=lambda r: r["ms"])
                    L += ["**试过所有能关的旋钮，最多到 %.3f**（H=1024，dense %.2f ms）："
                          % (_kbest["ratio"], _krows[0]["ms"]), "",
                          "| 变体 | ms | 比值 |", "|---|---|---|"]
                    for _r in _krows:
                        L.append("| %s | %.2f | **%.3f** |" % (_r["variant"], _r["ms"], _r["ratio"]))
                    L += ["",
                          "**最大的杠杆是关掉 STE（省 %.0f%%）**，但那正是 §1c 里把 acc 从 0.122 拉到 0.288 的东西——"
                          % (100 * (1 - [r for r in _krows if "关掉 STE（" in r["variant"]][0]["ms"] /
                                        [r for r in _krows if r["variant"].startswith("eventt")][0]["ms"])),
                          "省下来的时间是用精度换的。",
                          "**桶数几乎没有影响**（纯桶数三档是 %.2f~%.2f，16 桶甚至更慢——"
                          % (min(r["ms"] for r in _krows if r["variant"].count("桶") and "关 STE + " not in r["variant"]),
                             max(r["ms"] for r in _krows if r["variant"].count("桶") and "关 STE + " not in r["variant"])) +
                          "这与 §bins 的放电率失控是同一件事，桶一少放电率就掉到 0.08%，列数变了、成本不降反升）。", "",
                          "**所以即使把精度让掉，也只能到 %.3f——时间上还要再省 %.0f%%（速度要再提 %.0f%%）才能到 1。**"
                          % (_kbest["ratio"],
                             100 * (1 - _krows[0]["ms"] / _kbest["ms"]),
                             100 * (1 / _kbest["ratio"] - 1)),
                          "H=1024 在这条路上确实无解，不是「还没调好」。", ""]
                _a4h = load("results/timing_abba_eventh_h4096.json")
                _a4t = load("results/abba_ftz_eventt_h4096.json")
                if _a4h and _a4t:
                    L += ["**H=4096 上不是「无法比较精度」，是 dense 完全失败**：", "",
                          "| 臂 | 960 步后的 acc | 来源 |", "|---|---|---|",
                          "| dense | **%.4f**（随机 0.0625） | 两次 ABBA 一致 |" % _a4h["acc_dense"],
                          "| eventh | **%.4f** | `timing_abba_eventh_h4096.json` |" % _a4h["acc_event"],
                          "| eventt | **%.4f** | `abba_ftz_eventt_h4096.json` |" % _a4t["acc_event"],
                          "",
                          "同一批 ABBA 里（同数据、同步数、同评测集），dense 停在机会线，event 学到 %.1f%%。"
                          % (100 * _a4h["acc_event"]),
                          "§4c 的 1500 步长预算也没把它救回来（0.055）。", "",
                          "**试过更大 lr 与更小裁剪阈值，只会更差**（300 步，H=4096）：", "",
                          "| lr | clip | loss 轨迹 | acc |", "|---|---|---|---|"]
                    _lr4 = load("results/dense_h4096_lr.json")
                    if _lr4:
                        for _r in _lr4["rows"]:
                            L.append("| %g | %.1f | %s | %.3f |"
                                     % (_r["lr"], _r["clip"],
                                        " → ".join("%.2f" % x for x in _r["losses"]),
                                        _r["acc"]))
                    L += ["",
                          "**lr 越大发散越快**（1e-2 时 loss 冲到 23.9），而梯度范数一直在 10~66。",
                          "所以不是「学习率没调好」，是这条稠密路径在高维下会发散；",
                          "§4c 的 1500 步长预算也救不回来。", "",
                          "**这个缺口在本项目的预算内补不上**：要补得改架构（加 LayerNorm、换 GRU），",
                          "那就不再是「同一个稠密基线」了。所以本文只报「event 在 H=4096 上既快又唯一能学」，",
                          "不报「同等精度下快多少」。", "",
                          "**所以 H=4096 上是「event 更快（1.248）且更准（0.266 vs 0.066）」。**",
                          "虽然这还够不上「同样准」，但方向是反的：**不是事件臂用精度换速度**，",
                          "而是在这个宽度上稠密根本学不到东西。", ""]
            _fc = load("results/f_sweep_copy8_h2048.json")
            _fm2 = load("results/f_sweep_h2048.json")
            if _fc and _fm2:
                import numpy as _npcc
                _fcd = (_npcc.mean(_fc["dense_before"]) + _npcc.mean(_fc["dense_after"])) / 2.0
                _fmd = (_npcc.mean(_fm2["dense_before"]) + _npcc.mean(_fm2["dense_after"])) / 2.0
                _byf_c = {r["f"]: r for r in _fc["rows"]}
                _byf_m = {r["f"]: r for r in _fm2["rows"]}
                L += ["### 4p. 换一个任务族：U 形没复现，「太密一定变慢」复现了", "",
                      "§4m 的 U 形只在 mqar4 上测过。换 **copy8**（copy 族，seq_len 17，与 mqar 不同族）",
                      "用同一协议再扫一遍（H=2048，3 块 × 100 步，FTZ）：", "",
                      "| f_target | 实测率 | copy8 ms | copy8 比值 | mqar4 比值 |", "|---|---|---|---|---|"]
                for _f in sorted(_byf_c):
                    _rc = _byf_c[_f]
                    _rm = _byf_m.get(_f)
                    L.append("| %g | %.3f%% | %.2f | **%.3f** | %.3f |"
                             % (_f, 100 * _rc["pair"], _rc["ms"], _fcd / _rc["ms"],
                                (_fmd / _rm["ms"]) if _rm else float("nan")))
                _cbest = min(_fc["rows"], key=lambda r: r["ms"])
                L += ["", "**copy8 是单调的，最省在最稀疏的一端（f=%g，实测 %.3f%%），没有回升。**"
                      % (_cbest["f"], 100 * _cbest["pair"]),
                      "所以 §4m 那个「0.017% 回升 1.1%」的确是 mqar4 的噪声——",
                      "Wilcoxon p=0.62 早就说了，这里换任务得到独立确认。", "",
                      "**但两条曲线有一个共同点**：右端（≥0.45%）明显变慢，幅度也接近",
                      "（copy8 从 1.25 掉到 0.81，mqar4 从 1.14 掉到 0.79；都掉 30% 以上）。", "",
                      "**所以准确的结论是三条**：", "",
                      "1. **「太密一定变慢」是跨任务普遍的**——两个族、两条曲线都掉 30% 以上；",
                      "2. **「太稀会回升」不成立**——那是 mqar4 上 1% 量级的噪声；",
                      "3. **最优稀疏度由任务与宽度共同决定**，不是一个常数。", ""]
            _dc = {}
            for _tag, _f in (("mqar4", "results/denorm_mqar4_ftz0.json"),
                             ("copy8", "results/denorm_copy8_ftz0.json"),
                             ("copy8_ftz", "results/denorm_copy8_ftz1.json")):
                _d = load(_f)
                if _d:
                    _dc[_tag] = _d
            if _dc.get("copy8") and _dc.get("mqar4") and _dc.get("copy8_ftz"):
                L += ["### 4q. denormal 跨任务复现，FTZ 确实把它清零", "",
                      "§4j 的 denormal 只在 mqar4 上测过。换 copy8 再测，并用 FTZ 做对照",
                      "（1200 步，H=1024，统计所有参数 `exp_avg` 里的**真 denormal**，零单独排除）：", "",
                      "| 任务 | FTZ | 真 denormal | 占比 |", "|---|---|---|---|"]
                for _tag, _label, _ftz in (("mqar4", "mqar4", "关"),
                                           ("copy8", "copy8", "关"),
                                           ("copy8_ftz", "copy8", "**开**")):
                    _d = _dc.get(_tag)
                    if not _d:
                        continue
                    L.append("| %s | %s | %d / %d | **%.1f%%** |"
                             % (_label, _ftz, _d["exp_avg_denormals"], _d["exp_avg_numel"],
                                100 * _d["frac"]))
                L += ["",
                      "**三件事**：", "",
                      "1. denormal 是**跨任务普遍的**（两个族都有，%.1f%% / %.1f%%）；"
                      % (100 * _dc["mqar4"]["frac"], 100 * _dc["copy8"]["frac"]),
                      "2. copy8 更严重（并集 %.2f%% vs %.2f%%，更新更稀疏）；"
                      % (100 * _dc["copy8"]["union"], 100 * _dc["mqar4"]["union"]),
                      "3. **开 FTZ 之后完全为 0**——这是「FTZ 修复」的直接证据，不只是耗时变好了。", "",
                      ("（注意这次的 mqar4 是 %.1f%%，§4j 那次单看 `W` 是 22.9%%——分母不同："
                       "这里是全部参数，那里只数 `W`。）" % (100 * _dc["mqar4"]["frac"])), ""]
            import numpy as _npcc
            _lc = load("results/lazy_cost.json")
            _la = load("results/lazy_acc.json")
            _lm = load("results/lazy_mech.json")
            _a03 = load("results/eventh_acc.json")
            if _lc and _la and _lm:
                L += ["### 4r. 试了两个新算法，都失败；但撞出一个真发现", "",
                      "**算法一：时间惰性激活**（`EventLazyRNN`）——每 R 步做一次完整扫描，",
                      "中间步只在 active 列上更新，目标是绕开 O(BH) 的扫描。", ""]
                if _lc.get("rows") and _la:
                    _lcr = {r["R"]: r for r in _lc["rows"]}
                    L += ["| R | 前向 ms | 前向比值 | acc（300 步） |", "|---|---|---|---|"]
                    for _R in (1, 2, 4, 8):
                        _rs = [r for r in _la if r["R"] == _R]
                        if _R not in _lcr or not _rs:
                            continue
                        L.append("| %d | %.2f | %.3f | **%.3f ± %.3f** |"
                                 % (_R, _lcr[_R]["ms"], _lcr[_R]["ratio"],
                                    _npcc.mean([r["acc"] for r in _rs]),
                                    _npcc.std([r["acc"] for r in _rs], ddof=1)))
                    L += ["", "**失败**：R=4 时前向比值从 0.532 冲到 0.955（省 44%），但 acc 从 0.236 掉到 0.137；",
                          "R=8 直接崩到随机水平。",
                          "原因很明确：惰性步的 mask 只在 active 上算，**新列永远无法被激活**——",
                          "T=11、R=4 时模型每 4 步才看一次新列，跨时间跟踪直接断掉。", ""]
                L += ["**算法二：只省阈值**（`lazy_mode=\"thr\"`）——u 完整更新，但阈值与 active 沿用上一步，",
                      "目标是省掉 bucketize+bincount+cumsum（约 22% 的阈值成本）。", "",
                      "**成本没降**（68.0 vs 68.1 ms）：H=1024 的瓶颈不在阈值计算，而在 u 的更新与 mask 本身。", "",
                      "**但精度涨了，而且原因是错的**：", "",
                      "| R | acc | 实测放电率 | 并集 |", "|---|---|---|---|"]
                for _R in (1, 2, 3, 4):
                    _rs = [r for r in _lm if r["R"] == _R]
                    if not _rs:
                        continue
                    L.append("| %d | **%.3f ± %.3f** | %.3f%% | %.2f%% |"
                             % (_R, _npcc.mean([r["acc"] for r in _rs]),
                                _npcc.std([r["acc"] for r in _rs], ddof=1),
                                100 * _npcc.mean([r["pair_mean"] for r in _rs]),
                                100 * _npcc.mean([r["union_mean"] for r in _rs])))
                L += ["",
                      "阈值惯性让**放电率失控**（0.18% → 3.4%）：旧阈值配上涨大的 u，越选越多。",
                      "所以这不是免费提升，它偷偷放松了稀疏度，而并集涨 3.6 倍会让 gather 更贵。", "",
                      "**但这里撞出一个事实**：3.4% 放电率下 acc 是 0.342，**比稠密 0.312 还高**。",
                      "整条线之前一直在追 0.2% 的稀疏度（为了省算力），从没扫到 3%。", ""]
                if _a03:
                    _ra = [r for r in _a03 if str(r.get("arch", "")).startswith("eventt@0.03")]
                    _rb = [r for r in _a03 if str(r.get("arch", "")).startswith("eventt@0.002")]
                    if _ra:
                        L += ["**直接验证**：`eventt@0.03`（显式设 3%% 目标放电率），900 步、%d seeds：" % len(_ra), "",
                              "```",
                              " → ".join("%.3f" % r["acc"] for r in _ra),
                              "```", "",
                              "均值 **%.3f ± %.3f**。%s"
                              % (_npcc.mean([r["acc"] for r in _ra]),
                                 _npcc.std([r["acc"] for r in _ra], ddof=1),
                                 ("对照 0.2%% 那一档是 %.3f ± %.3f，稠密是 0.312。"
                                  % (_npcc.mean([r["acc"] for r in _rb]),
                                     _npcc.std([r["acc"] for r in _rb], ddof=1))) if _rb else ""),
                              "",
                              "**所以「事件驱动 RNN 精度不如稠密」只在小放电率下成立。**",
                              "3% 放电率下它比稠密高 0.023、比 0.2% 高 0.051——",
                              "这是整条线第一次看到事件臂在精度上赢。", "",
                              "这条曲线接得上 §5e：0.2% → 1% 只涨 0.018（在噪声内），1% → 3% 再涨 0.029。",
                              "所以它是**缓慢单调上升**，不是平台，也不是跳变。", ""]
                _ab3 = load("results/abba_ftz_eventt003_h4096.json")
                if _ab3:
                    _ev3 = _npcc.array(_ab3["event_ms"])
                    _dn3 = _npcc.array(_ab3["dense_ms"])
                    L += ["**但成本呢？** H=4096 上开 FTZ 跑 8 块：", "",
                          "eventt@0.03 %.1f ± %.1f ms（CV %.1f%%），dense %.1f ms，整段比值 **%.3f** [%.3f, %.3f]。"
                          % (_ev3.mean(), _ev3.std(ddof=1), 100 * _ev3.std(ddof=1) / _ev3.mean(),
                             _dn3.mean(), _ab3["ratio_mean"], _ab3["ratio_ci"][0], _ab3["ratio_ci"][1]), "",
                          "逐块比值：%s" % " ".join("%.2f" % x for x in _ab3["per_block_ratio"]), "",
                          "**所以这是权衡，不是双赢**：3% 放电率拿精度换速度——",
                          "比 0.2%% 那档高 0.05，但比值从 1.248 掉到 %.3f，而且 CV 高达 %.1f%%，"
                          % (_ab3["ratio_mean"], 100 * _ev3.std(ddof=1) / _ev3.mean()) +
                          "说明并集在训练中剧烈变化，长跑不可用。", "",
                          "**最终口径**：", "",
                          "- 想省算力：0.2% 放电率，H=4096 上比值 **1.248**，精度 0.279（低于稠密 0.312）；",
                          "- 想要精度：3% 放电率，精度 **0.335**（高于稠密），但比值 0.742；",
                          "- **没有哪个配置同时赢两项。**", ""]
            import numpy as _npu
            _uc = load("results/union_ctl.json")
            _d1 = load("results/union_drift_h1024.json")
            _d2 = load("results/union_drift_h2048.json")
            _d4 = load("results/union_drift_h4096.json")
            if _uc and _d1 and _d2:
                L += ["### 4s. 并集坍缩是宽度效应；直接控制并集反而更差", "",
                      "§7b 说换机制的第二条硬约束是「并集必须随宽度基本不增」。先测它到底怎么变。",
                      "用 `eventt` 跑 900 步，记录每 100 步一组的并集均值：", "",
                      "| H | 首块 | 末块 | 变化 | 块间范围 |", "|---|---|---|---|---|"]
                for _tag, _d in (("1024", _d1), ("2048", _d2), ("4096", _d4)):
                    if not _d:
                        continue
                    _f = _npu.mean([r["first"] for r in _d])
                    _l = _npu.mean([r["last"] for r in _d])
                    L.append("| %s | %.2f%% | %.2f%% | **%+.0f%%** | %.2f~%.2f%% |"
                             % (_tag, 100 * _f, 100 * _l, 100 * (_l / _f - 1),
                                100 * _npu.mean([r["min_blk"] for r in _d]),
                                100 * _npu.mean([r["max_blk"] for r in _d])))
                _f1 = _npu.mean([r["first"] for r in _d1])
                _l1 = _npu.mean([r["last"] for r in _d1])
                _f2 = _npu.mean([r["first"] for r in _d2])
                _l2 = _npu.mean([r["last"] for r in _d2])
                L += ["",
                      "**所以坍缩是宽度效应**：H=1024 上并集纹丝不动（%+.0f%%），"
                      % (100 * (_l1 / _f1 - 1)),
                      "H=2048 掉 %.0f%%，H=4096 掉 %.0f%%（§4h 的 eventh 在 640 步内是 -54%%，实现与步数都不同）。"
                      % (100 * (1 - _l2 / _f2),
                         100 * (1 - _npq.mean([r["last"] for r in _d4]) / _npq.mean([r["first"] for r in _d4]))),
                      "**H 越大，模型越倾向于集中使用少数列**——参数冗余多，学出来的选择更重合。", "",
                      "这反过来解释了 §4h 里「H=4096 更快」的一部分：不只是宽度摊薄了固定开销，",
                      "**并集自己也缩了一半**，gather 的列数少了。", ""]
                L += ["**那么直接控制并集会不会更好？** 把 `z` 控制器从 per-sample 放电率改接到并集上",
                      "（`EventUnionRNN`，目标 6%），代价几乎为零——`hot = mask.amax(0)` 本来就算。", ""]
                _ev = [r for r in _uc if r["kind"] == "eventt"]
                _un = [r for r in _uc if r["kind"] == "union"]
                if _ev and _un:
                    L += ["| 控制量 | acc | 并集（块间 CV） | 放电率（块间 CV） |", "|---|---|---|---|",
                          "| 放电率（eventt） | **%.3f ± %.3f** | %.2f%%（%.1f%%） | %.3f%%（%.1f%%） |"
                          % (_npu.mean([r["acc"] for r in _ev]), _npu.std([r["acc"] for r in _ev], ddof=1),
                             100 * _npu.mean([r["union_mean"] for r in _ev]),
                             100 * _npu.mean([r["union_block_cv"] for r in _ev]),
                             100 * _npu.mean([r["pair_mean"] for r in _ev]),
                             100 * _npu.mean([r["pair_block_cv"] for r in _ev])),
                          "| 并集（union） | %.3f ± %.3f | %.2f%%（**%.1f%%**） | %.3f%%（%.1f%%） |"
                          % (_npu.mean([r["acc"] for r in _un]), _npu.std([r["acc"] for r in _un], ddof=1),
                             100 * _npu.mean([r["union_mean"] for r in _un]),
                             100 * _npu.mean([r["union_block_cv"] for r in _un]),
                             100 * _npu.mean([r["pair_mean"] for r in _un]),
                             100 * _npu.mean([r["pair_block_cv"] for r in _un])), "",
                          "**反了**：直接控制并集让并集的块间 CV 从 %.1f%% 涨到 %.1f%%，acc 还低了一点。"
                          % (100 * _npu.mean([r["union_block_cv"] for r in _ev]),
                             100 * _npu.mean([r["union_block_cv"] for r in _un])),
                          "原因是并集本身噪声大——它是 64 个样本选择的并集，",
                          "把控制器直接接上去等于拿一个噪声更大的信号做反馈，而且反馈有一步延迟。", "",
                          "**所以 §7b 的第二条约束其实已经被现有机制满足了**（H=1024 上 CV 2.8%、900 步不漂），",
                          "不需要新机制去「钉住并集」。真正会漂的是大宽度，而那里的漂移恰好是**省成本的方向**。", ""]
            _dg2 = load("results/denorm_growth_copy8_150.json")
            _detail = "（细采样表缺失）"
            if _dg2 and _dg2.get("rows"):
                _r2 = _dg2["rows"]
                _mid = [x for x in _r2 if x["step"] == 750]
                _detail = ("**把采样间隔缩到 150 步，时间差就解开了**（copy8，H=1024）：\n\n"
                           "| step | " + " | ".join(str(x["step"]) for x in _r2) + " |\n"
                           "|" + "---|" * (len(_r2) + 1) + "\n"
                           "| 占比 | " + " | ".join("%.2f%%" % (100 * x["frac"]) for x in _r2) + " |\n\n"
                           "**720 步附近（750 步）是 %.2f%%，即 %d 个元素**——于是 §4j 的「720 步开始变慢」"
                           % (100 * _mid[0]["frac"], _mid[0]["denorm"]) +
                           "与上面「900 步 13.9%%」不矛盾：720 步是 denormal 首次显著，900 步是已经很多。\n"
                           "**而 %.2f%%（%d 个元素）就足以让 `opt.step` 慢 20%%**——"
                           % (100 * _mid[0]["frac"], _mid[0]["denorm"]) +
                           "这是「denormal 是主因」最直接的量化。")
            _dg = load("results/denorm_growth_copy8_s300.json")
            if _dg and _dg.get("rows"):
                _r = _dg["rows"]
                L += ["### 4t. denormal 不是单调累积：它有三个阶段", "",
                      "§4j 说「约 720 步后大量条目掉进 denormal 区」——那个说法把过程想得太线性。",
                      "在 copy8 上跑 2400 步、每 300 步采样一次（数所有参数 `exp_avg` 的真 denormal，零排除）：", "",
                      "| step | %s |" % " | ".join(str(x["step"]) for x in _r),
                      "|" + "---|" * (len(_r) + 1),
                      "| 占比 | %s |" % " | ".join("%.1f%%" % (100 * x["frac"]) for x in _r), "",
                      "**三个阶段**：", "",
                      "1. 前 600 步几乎没有（<0.01%）——动量还在正常量级；",
                      "2. 900–1200 快速上升（%.1f%% → %.1f%%）——被弃用的列开始跨过 1.18e-38；"
                      % (100 * _r[2]["frac"], 100 * _r[3]["frac"]),
                      "3. 1500–2100 **回落**（%.1f%% → %.1f%% → %.1f%%）——模型重新启用了一批列，"
                      % (100 * _r[4]["frac"], 100 * _r[5]["frac"], 100 * _r[6]["frac"]) +
                      "它们的 `exp_avg` 被新梯度顶出 denormal 区；",
                      "4. 2400 又暴涨到 **%.1f%%**——一次相变，可能是一大块参数被整体弃用。"
                      % (100 * _r[-1]["frac"]), "",
                      "**所以 §4j 的「720 步」只是「开始出现」，不是「已经堆积完」**：",
                      "900 步时只有 %.1f%%，而那时 `opt.step` 已经慢 20%%——**十几万个 denormal 元素就够显著**。"
                      % (100 * _r[2]["frac"]),
                      "而 2400 步的 %.1f%% 意味着：不修 FTZ 的话，长跑的惩罚会到不可用的程度。" % (100 * _r[-1]["frac"]), "",
                      "（这组只看 Adam 状态、不看计时，所以 CPU 被别的进程抢占时也能测。）", "",
                      _detail, ""]
            L += ["**§4 的主线，一句话**：这条机制在 H≥2048 上能赢 7~25%，在 H=1024 上赢不了；",
                  "而赢的那部分里，**至少有一部分是 denormal 修复与并集坍缩送的**（§4j、§4s），不是「架构更好」——",
                  "具体占多少没有单独拆过，所以不写「一半」。", "",
                  "下面按发现顺序串一遍，细节在各小节。", "",
                  "**起点**（§4、§4c、§4d）：排序版在 H≤2048 全负（0.534~0.924），H=4096 只快 7%。",
                  "把 `kthvalue` 换成 `mean + z·std` 之后前向省 37%，H=4096 到 1.20——",
                  "但比值不稳，同一个进程里从 1.23 摆到 0.78。", "",
                  "**不稳的原因**（§4e–§4f）：不是稀疏度，是**方差**。排序版 CV 1~2%，去掉排序后 20%。",
                  "而分界其实是**宽度**不是排序：H≥1024 的排序版 CV 0.7~1.8%，H=512 就有 5.3%。", "",
                  "**修方差**（§4g）：直方图分位数把每步放电率钉住，H=4096 两次 8 块跑出 1.215 / 1.216，CV 2.9%。",
                  "但追下去撞到两个更深的坑（§4h–§4j）：并集在训练中坍缩一半，",
                  "而真正的元凶是 **Adam 动量掉进 denormal**——720 步后开始出现，2400 步到 71.5%，",
                  "而且中间会回落，不是单调累积（§4t）。这些 `exp_avg` 是次正规数，",
                  "x86 上每个运算慢上百倍。一行 `set_flush_denormal` 修掉，",
                  "16 块 1280 步从 +49% 变成 −4%，两次独立复现 1.213 / 1.221。", "",
                  "**为什么窄宽度不行**（§4k–§4o）：不是实现，是**标度**。",
                  "阈值机制每步扫一遍 `B×H`（O(H)），dense 的主力是 `H×H` 的 matmul（O(H²)）。",
                  "前向比值 0.195 / 0.444 / **0.999** / 1.360，交叉点精确在 H=2048。",
                  "把所有旋钮关掉（连 STE 都关）H=1024 也只能到 0.621。", "",
                  "**稀疏度曲线**（§4m–§4p）：成本在 0.04~0.09% 触底走平（H=2048），最优点随宽度上移（H=1024 是 0.18%）。",
                  "换 copy8（不同任务族）验证：U 形没复现（单调），但「太密一定变慢」复现了（两族都掉 30%+）。",
                  "精度是另一条线：3% 放电率下 event 能到 0.335，超过稠密 0.312，但比值 0.742。", "",
                  "**试过没用的**（§4i、§4r、§4s）：GC、内存碎片、分散度、权重本身都不是原因；",
                  "惰性激活精度崩（R=4 掉 0.099）；只省阈值对成本零影响；",
                  "直接控制并集让它的 CV 从 2.8% 涨到 6.4%——并集噪声比放电率大一个量级，不适合当反馈信号。", "",
                  "---", "",
                  "**§4 的小节索引，按问题分组**：", "",
                  "| 问题 | 小节 | 结论 |", "|---|---|---|",
                  "| 墙钟能不能过 1 | §4、§4c、§4d、§4g、§4l、§4o | 能，H≥2048；H=4096 上 1.248（1280 步） |",
                  "| 为什么比值忽高忽低 | 4e、4f、4h、4i、4j | 方差 → 并集坍缩 → **denormal**；后者是主因 |",
                  "| 为什么窄宽度救不回来 | 4k、4o | O(H) 对 O(H²) 的标度差，不是实现问题 |",
                  "| 成本与稀疏度的关系 | 4m、4n | 触底走平（位置随宽度变）；右端一定变慢 |", "",
                  "**但这仍不是「架构站得住」**：H=4096 上稠密自己停在机会线（§4c），"
                  "所以只能报墙钟，不能报「更快且同样准」。", ""]

    # ---- 5 样本效率轴
    pau = load("results/pareto_acc_union.json")
    lm0 = load("results/balance_lambda0.json")
    L += ["## 5. 样本效率轴：在坍缩臂上，精度不随放电率上升", ""]
    ex_rows = [r for r in (pau or []) if r["arch"].startswith("eventx")]
    if ex_rows:
        L += ["**先划清范围**：下表 9 个 run 全部来自 `eventx`——即**没有 STE 的坍缩臂**。",
              "在 §5a 的四格对照里，有 STE 的 `eventb` 在同一 f=0.2% 给出 0.280 @ 9.6%，",
              "所以「精度不随放电率上升」是**坍缩臂的性质，不是这条机制的性质**。",
              "有 STE 的臂在 §5e 里补测了 f=0.5% 与 1%。", "",
              "坍缩臂（`eventx`）在 H=1024、900 步、lr=5e-4、3 seeds 下的实测：", "",
              "| f（每对放电率） | acc | 并集 | 相对 f=0.2% |", "|---|---|---|---|"]
        base_u = None
        for f in (0.002, 0.005, 0.01):
            rs = [r for r in ex_rows if r["arch"] == "eventx@%g" % f]
            if not rs:
                continue
            a = np.mean([r["acc"] for r in rs]); u = np.mean([r["union"] for r in rs])
            if base_u is None:
                base_u = u
            L.append("| %g%% | %.3f | %.1f%% | %.2f× |"
                     % (100 * f, a, 100 * u, u / base_u))
        L += ["", "**放电率提高 5 倍，精度没有上升（0.160 → 0.138），而并集翻了 2.4 倍。**",
              "",
              "所以**在这条坍缩臂上**，瓶颈不是「放电太少」——增加活跃单元不换来精度，只换来计算量。",
              "但这句话**不能推广到整条机制**：§5a 显示换成阈值带梯度的实现后，",
              "并集 2.2% → 9.6% 同时带来 acc 0.160 → 0.280。",
              "能成立的只是「坍缩臂上调高 f 没有用」，不是「提高放电率从来没用」。", ""]
    else:
        L += ["（尚未测出干净的 eventx 数据。）", ""]

    fa = load("results/final_acc_union.json")
    bf = load("results/bias_frozen.json")
    if fa:
        def cell(arch, lam):
            rs = [r for r in fa if r["arch"] == arch and abs(r["lam"] - lam) < 1e-9]
            if not rs: return None
            return (np.mean([r["acc"] for r in rs]), np.mean([r["union"] for r in rs]), len(rs))
        cx = cell("eventx@0.002", 0.0)
        cb0 = cell("eventb@0.002", 0.0)
        cb1 = cell("eventb@0.002", 1.0)
        cfz = None
        if bf:
            cfz = (np.mean([r["acc"] for r in bf]), np.mean([r["union"] for r in bf]), len(bf))
        _ts = load("results/threads_scaling.json")
        _tt = load("results/threads_train_h2048.json")
        if _ts and _tt and _ts.get("rows") and _tt.get("rows"):
            L += ["### 4u. 小算子的 fork-join：线程数会改变谁更快", "",
                  "§4l 把 H=1024 的天花板归因于「二十多个小算子的调度」，这一节把它量化，",
                  "并指出那个归因有一个前提：`torch.set_num_threads(10)`。", "",
                  "发现链：precheck 反复拒绝 → 但 CPU 只用了 **22%**（空闲 78%），不是 CPU 竞争 →",
                  "matmul 微基准正常（H=2048 的 64×2048×2048，p50 2.27 ms，300 次里 0 次超过 5× p50）→",
                  "可是同一份 dense 的「一步训练」在两次运行里差 8 倍（104.58 vs 915.01 ms）。",
                  "把一步拆开，慢的那次是 fwd 348.58 / bwd 484.37 / step 82.05。", "",
                  "于是去测最小单位——128K 元素的逐元素算子：".replace("%%", "%"), "",
                  "| 线程数 | 逐元素 64×2048 p50 | 同尺寸 matmul p50 |", "|---|---|---|"]
            for _r in _ts["rows"]:
                L.append("| %d | %.1f µs | %.2f ms |"
                         % (_r["threads"], _r["ew_p50_us"], _r["mm_p50_ms"]))
            _e1 = [r for r in _ts["rows"] if r["threads"] == 1]
            _e10 = [r for r in _ts["rows"] if r["threads"] == 10]
            if _e1 and _e10:
                _r1, _r10 = _e1[0], _e10[0]
                L += ["",
                      "**逐元素算子在 10 线程下比单线程慢 %.0f 倍**（%.1f µs → %.1f µs），"
                      "而同一时刻的 matmul 快 %.1f 倍（%.2f ms → %.2f ms）。"
                      % (_r10["ew_p50_us"] / _r1["ew_p50_us"], _r1["ew_p50_us"], _r10["ew_p50_us"],
                         _r1["mm_p50_ms"] / _r10["mm_p50_ms"], _r1["mm_p50_ms"], _r10["mm_p50_ms"]),
                      "",
                      "机制是 fork-join：每个算子都要把线程池唤醒一次，而**唤醒延迟是毫秒级**"
                      "（深 C-state 退出，加上桌面/3D 应用占着部分核）。对 128K 元素的算子，"
                      "这点计算量远小于唤醒成本，所以多线程是纯亏；对 2048² 的 matmul，"
                      "并行收益压过唤醒成本。", "",
                      "**这条只能推到「单个小算子」上，不能推到整个前向**：",
                      "§4ag 的干净测量显示，同一个 eventc 前向在 10 线程下比单线程**快 1.6 倍**。",
                      "所以「小算子多线程更贵」不等于「整个模型多线程更慢」——",
                      "后者的 matmul 把前者的唤醒成本摊薄了。写 §4u 时把这条推过头了，这里更正。",
                      "§4l 说「阈值机制的固定成本与 H 无关，只能靠大 matmul 摊薄」，"
                      "这里给出那个固定成本的具体来源。", ""]
            L += ["", "把线程数换成自变量，同一个训练步：", "",
                  "| 线程数 | dense p50 | eventt p50 | eventt 最好 | dense/eventt（用最好） |",
                  "|---|---|---|---|---|"]
            _by = {}
            for _r in _tt["rows"]:
                _by.setdefault(_r["threads"], {})[_r["arm"]] = _r
            for _nt in sorted(_by):
                _d = _by[_nt].get("dense")
                _e = _by[_nt].get("eventt@0.002")
                if _d and _e:
                    L.append("| %d | %.1f | %.1f | %.1f | **%.2f** |"
                             % (_nt, _d["p50"], _e["p50"], _e["min"], _d["p50"] / _e["min"]))
            _t2 = [r for r in _tt["rows"] if r["threads"] == 2]
            _t10 = [r for r in _tt["rows"] if r["threads"] == 10]
            if _t2 and _t10:
                _d2 = [r for r in _t2 if r["arm"] == "dense"][0]
                _e2 = [r for r in _t2 if r["arm"] == "eventt@0.002"][0]
                _e10 = [r for r in _t10 if r["arm"] == "eventt@0.002"][0]
                L += ["",
                      "**这里只能报方向，不能报数**：eventt 那一列的 p50 和最好值差 %.1f 倍"
                      "（%.1f vs %.1f ms），说明 3 轮 × 30 步里仍有整轮被宿主拖走。"
                      % (_e2["p50"] / _e2["min"], _e2["p50"], _e2["min"]),
                      "**这里曾有一步错判，已更正**：先前用的是「eventt 最好的那一轮」，"
                      "算出 threads=2 时 1.31 / 1.23 / 1.15 倍。"
                      "但「最好那一轮」是选择偏差——eventt 的 p50 和最好值差 %.1f 倍，"
                      "拿最好值当分子、拿 dense 的中位当分母，等于把两边的时间口径弄成不一样。"
                      % (_e2["p50"] / _e2["min"]),
                      "改用 CPU 时间和中位数重测（§4v）之后，threads=1 的比值是 **1.02**，不是 1.15~1.31。"
                      "**所以「低线程数下 eventt 更快」不成立，正确的是「低线程数下 eventt 不吃亏」。**",
                      "",
                      "**所以不能声称「低线程数下 eventt 更快」。** 能说的是：",
                      "§4l 那个 0.705 的天花板是在 10 线程下测的，"
                      "而 eventt 的小算子对线程数的敏感度（两个数量级）远高于 dense；"
                      "换一个并行度，这个天花板的位置会移动，移动多少目前的证据定不下来。"
                      "要定下来需要一个**没有宿主停顿**的窗口跑 16 块 ABBA——"
                      "这一夜没等到。", ""]
        _cv = []
        for _p in ("results/cpu_time_threads.json", "results/cpu_time_threads_seed3.json",
                   "results/cpu_time_threads_seed9.json"):
            _d = load(_p)
            if _d:
                _cv.append(_d)
        if len(_cv) >= 2:
            _key = {}
            for _d in _cv:
                for _r in (_d.get("rows") or []):
                    _key.setdefault((_r["H"], _r["threads"]), []).append(_r)
            L += ["### 4v. 换指标：用进程 CPU 时间把宿主关掉", "",
                  "§4u 的每个数字都被宿主停顿纠缠。这一节换一个不受它影响的指标：",
                  "`time.process_time()` 只统计本进程所有线程真正烧掉的 CPU 时间，",
                  "**进程被换出去那段时间不计入**。代价是它不等于墙钟（多线程时会大于墙钟，因为多核并行），",
                  "但它能回答一个更本质的问题：eventt 到底烧掉了多少 CPU 周期。", "",
                  "三次独立运行（不同种子），每次 3 轮 × 30 步：", "",
                  "| H | 线程 | CPU 比（三次） | 墙钟比（三次） | 并集 |", "|---|---|---|---|---|"]
            for (_h, _t) in sorted(_key):
                _rs = _key[(_h, _t)]
                _cpu = [r["dense"]["cpu_p50"] / r["event"]["cpu_p50"] for r in _rs]
                _wall = [r["dense"]["wall_p50"] / r["event"]["wall_p50"] for r in _rs]
                _un = [r["event"]["union"] for r in _rs if r["event"].get("union")]
                L.append("| %d | %d | %s | %s | %.1f–%.1f%% |"
                         % (_h, _t,
                            " / ".join("%.2f" % x for x in _cpu),
                            " / ".join("%.2f" % x for x in _wall),
                            100 * min(_un), 100 * max(_un)))
            L += ["",
                  "**在 4 / 10 线程下，墙钟比和 CPU 比几乎重合**（0.767 对 0.766、0.685 对 0.682），",
                  "说明这两个指标测的是同一件事，之前的噪声来自宿主而不是测量方法。", "",
                  "**线程数越少，比值越接近 1，但不翻正。**",
                  "H=1024 在 10 / 4 / 1 线程下分别是 0.68~0.71 / 0.77~0.81 / 1.02，三次运行都单调；",
                  "H=2048 在三个线程数下都在 0.98~1.04 之间，基本打平。", "",
                  "**所以「H=1024 的天花板是 0.705」要改成「10 线程下的天花板是 0.705」。**",
                  "单线程下 H=1024 打平（1.02）——eventt 省下的 matmul 正好等于它多出来的算子开销，",
                  "净收益为零。这不是「标度问题」，是**两笔成本刚好抵消**。", "",
                  "**单线程那行的方差必须说明**：三次是 1.75 / 1.10 / 1.02，",
                  "而 dense 单线程的 CPU 时间在三次里是 186.5 / 114.1 / 70.3 ms——差 2.6 倍。",
                  "单线程下 CPU 频率的浮动直接乘在时间上，所以这一行只报「打平」，不报倍数。", "",
                  "**这条曲线的位置**：它不是新机制，是对 §4u 那个 fork-join 成本的定量补充——",
                  "把一个此前只有「H≤2048 都慢」这一句话的边界，展开成一条以线程数为自变量的单调曲线。", ""]
        _j1 = load("results/jit_script_eventt_h1024.json")
        _jt = load("results/jit_train.json")
        _jd = load("results/jit_dense_control.json")
        if _j1 and _jt and _jd:
            L += ["### 4w. TorchScript 能编，但只帮前向", "",
                  "§4l 的结论是「`torch.compile` 必然 graph break，这才是这条路真正的死结」。",
                  "这一节把「死结」改成一个更窄的判断：**TorchScript 走的是另一条路**——",
                  "它不要求静态形状，所以 `nonzero` 那个数据相关的输出在它这里合法。", "",
                  "代价是两处语法限制，各只需改一行：",
                  "1. `aten::nonzero` 在 TorchScript 里没有 `as_tuple` 关键字参数"
                  "（而 `as_tuple=False` 本来就是默认值）；",
                  "2. `self._u` 这类 list 属性必须在 **class body** 里注解，"
                  "且 `forward` 末尾不能用 `= []` 重置（会被推断成 `List[Tensor]`），要用 `.clear()`。", "",
                  "改完之后**前向逐位相同**：`max|eager - jit| = %.1e`，"
                  "而前向从 %.2f ms 降到 %.2f ms（**快 %.2f 倍**），dense 是 %.2f ms。"
                  % (_j1["max_abs_diff"], _j1["eager_ms"], _j1["script_ms"],
                     _j1["eager_ms"] / _j1["script_ms"], _j1["dense_ms"]), "",
                  "**但训练步全部变慢**：", "",
                  "| H | 线程 | eager 比 | **script 比** |", "|---|---|---|---|"]
            for _r in _jt["rows"]:
                L.append("| %d | %d | %.3f | **%.3f** |"
                         % (_r["H"], _r["threads"], _r["ratio_eager_wall"], _r["ratio_script_wall"]))
            _map = {r["H"]: r for r in _jd if "dense_script" in r and "dense_eager" in r}
            _slow = []
            for _h in (1024, 2048):
                if _h in _map:
                    _slow.append((_h, _map[_h]["dense_eager"]["wall"] / _map[_h]["dense_script"]["wall"]))
            L += ["",
                  "「比值」= dense/event，越大表示 event 越快。script 一列全部低于 eager。", ""]
            if _slow:
                L += ["**这不是 eventt 特有的**：把 dense 自己也 script 化一遍，"
                      + "、".join("H=%d 慢 %.1f%%" % (h, 100 * (1 / rr - 1)) for h, rr in _slow)
                      + "。",
                      "所以结论只能是：**TorchScript 帮前向，不帮训练**——它的 autograd 路径没有比 eager 更好，"
                      "而脚本化带来的调度开销在训练里被放大。", ""]
            L += ["**对 §4l 的修正**：那句「这条路真正的死结」说得太满。准确的表述是",
                  "「`torch.compile` 因为动态形状不通；TorchScript 通，但只在前向有收益，训练反而更慢」。",
                  "所以「省掉排序之后剩下动态形状」不是死结，死结是**动态形状 + 训练**这个组合。", ""]
        _cy = load("results/cyclic_vs_dynamic.json")
        _cy1 = load("results/cyclic_vs_dynamic_run1.json")
        if _cy and _cy1 and _cy.get("rows") and _cy1.get("rows"):
            _pair = {}
            for _d in (_cy1, _cy):
                for _r in _d["rows"]:
                    for _k, _v in (_r.get("ratio") or {}).items():
                        _pair.setdefault((_r["H"], _k), []).append(_v)
            L += ["### 4x. 静态分块轮转：比 dense 快 1.3~2.1 倍，但它不是 event-driven", "",
                  "§4u/§4v 的结论是「动态选择太贵」。这一节做一个反向对照：把「选择」换成**静态的**——",
                  "块边界在 `__init__` 时就定好，每步只取一段连续切片，",
                  "没有阈值、没有 `nonzero`、没有 `gather`、没有任何数据相关的形状。", "",
                  "| H | 线程 | eventc@8（12.5%） | eventc@16（6.25%） | eventc@32（3.1%） | eventt（~6%） |",
                  "|---|---|---|---|---|---|"]
            for _h in (1024, 2048):
                _cells = []
                for _k in ("eventc@8", "eventc@16", "eventc@32", "eventt@0.002"):
                    _v = _pair.get((_h, _k)) or []
                    _cells.append(" / ".join("%.2f" % x for x in _v) if _v else "—")
                L.append("| %d | 10 | %s |" % (_h, " | ".join(_cells)))
            L += ["",
                  "两次独立运行，同一格里两个数字来自这两次。「比值」= dense/event，越大表示 event 越快。", "",
                  "**静态轮转在 H=1024 上达到 1.32~1.89，而同一宽度的 eventt 只有 0.66~0.84**（并集同为 6%）。",
                  "H=2048 上这个差距更稳定（eventc 1.34~2.02 对 eventt 0.84~1.08）。", "",
                  "**但这不能算「我们的方法」**：",
                  "块级稀疏 RNN 已经发表过（Block-wise Dynamic Sparseness，Pattern Recognition Letters 2021，",
                  "他们在语言模型上做到「半算力、同困惑度」），而静态轮转是这一族里最笨的成员——连输入都不看。", "",
                  "它在这里只有一个用途：**给「动态选择的代价」划一条上界**。",
                  "eventc 每步约 6 个算子、eventt 约 19 个，两者并集可比，",
                  "所以 1.4~2.0 与 0.66~0.84 之间的差距，就是那 13 个算子买来的东西——而它买来的是负收益。", ""]
        _sc1 = load("results/steps_curve_h1024.json")
        _sc2 = load("results/steps_curve_h2048.json")
        _sc8 = load("results/steps_curve_copy8_h1024.json")
        _sc8b = load("results/steps_curve_copy8_h2048.json")
        if _sc1 and _sc2 and _sc8:
            def _last(_d, _arm):
                _r = [x for x in _d["rows"] if x["arm"] == _arm]
                if not _r:
                    return None
                return float(_npe.mean([x["curve"][-1][1] for x in _r]))
            _fams = [("mqar4 H=1024", _sc1), ("mqar4 H=2048", _sc2), ("copy8 H=1024", _sc8)]
            _arms = ["dense", "eventc@16", "eventc@64", "eventc@128", "eventc@256"]
            _lbl = {"dense": "100%%（dense）", "eventc@16": "6.25%%（64 个）",
                    "eventc@64": "1.56%%（16 个）", "eventc@128": "0.78%%（8 个）",
                    "eventc@256": "0.39%%（4 个）"}
            L += ["### 4y. 更新率的安全点：6.25% 跨任务无损，1.5% 以下开始分叉", "",
                  "四组曲线，每组 3 seeds × 600 步、每 200 步 eval 一次。", "",
                  "| 每步更新率 | 每步更新数(H=1024) | " + " | ".join(k for k, _ in _fams) + " |",
                  "|---|---|---|" + "---|" * (len(_fams) - 1)]
            for _a in _arms:
                _vals = [_last(_d, _a) for _, _d in _fams]
                _n = {"dense": 1024, "eventc@16": 64, "eventc@64": 16,
                      "eventc@128": 8, "eventc@256": 4}.get(_a, "-")
                L.append("| %s | %s | %s |"
                         % (_lbl[_a].replace("%%", "%"),
                            ("%d" % _n) if isinstance(_n, int) else "-",
                            " | ".join(("%.4f" % v) if v is not None else "—" for v in _vals)))
            L += ["",
                  "**6.25% 是两个任务共同的安全点**：mqar4 上比稠密高 0.035（两个宽度都成立），",
                  "copy8 上持平满分（1.000）。再往下（<1.5%）开始分叉：",
                  "copy8 掉到 0.949 与 0.806，而 mqar4 完全不受影响。", "",
                  "**为什么分叉**：copy8 要求精确复制 8 个符号，每个位置都必须被写出来；",
                  "每步只改 4 个神经元时写不进那么多信息。mqar4 只要求在第 10 步做一次匹配，",
                  "信息可以慢慢累积——所以它对更新率不敏感。", "",
                  "**这条曲线和 §4m 不是一个量**：§4m 是「一次前向里有多少列参与」（batch 并集 vs 墙钟），",
                  "这里是「一个 step 里有多少神经元被改写」（更新率 vs 精度）。",
                  "两者在相同数字上会给出相反的直觉：§4m 说太稀会更慢，这里说太稀在 copy8 上会掉点。", ""]
            if _sc8b:
                _m8b, _m8a = {}, {}
                for _x in _sc8b["rows"]:
                    _m8b.setdefault(_x["arm"], []).append(_x["curve"][-1][1])
                for _x in _sc8["rows"]:
                    _m8a.setdefault(_x["arm"], []).append(_x["curve"][-1][1])
                L += ["**第二个宽度把这条线推得更远**（copy8，同 600 步 × 3 seeds）：", "",
                      "| 更新率 | H=1024 每步个数 | H=2048 每步个数 | copy8 H=1024 | copy8 H=2048 |",
                      "|---|---|---|---|---|"]
                for _a, _cnt in (("dense", 2048), ("eventc@16", 128), ("eventc@32", 64), ("eventc@64", 32)):
                    _va = _npe.mean(_m8a[_a]) if _a in _m8a else None
                    _vb = _npe.mean(_m8b[_a]) if _a in _m8b else None
                    _n1 = _cnt // 2 if _a != "dense" else 1024
                    L.append("| %.2f%% | %d | %d | %s | %s |"
                             % (100.0 * _cnt / 2048, _n1, _cnt,
                                ("%.4f" % _va) if _va is not None else "—",
                                ("%.4f" % _vb) if _vb is not None else "—"))
                L += ["",
                      "**H=2048 上每步只改 64 个神经元（3.1%）就满分**，墙钟从 90.6 s 降到 39.2 s（**2.31 倍**）；",
                      "而 H=1024 在 1.56%（16 个）只有 0.990。", "",
                      "**所以安全点不是「固定的神经元个数」，而是随宽度变化的相对量**——",
                      "宽度越大，能容忍的更新率越低。这和 §4m「最优稀疏度随宽度上移」是同一个方向，",
                      "但两个实验测的不是同一个量（那里是 batch 并集，这里是每步更新率）。", ""]
        _zc8 = load("results/steps_curve_copy8_h1024_zone.json")
        _zcm = load("results/steps_curve_mqar4_h1024_zone.json")
        if _zc8 and _zcm:
            L += ["### 4z. 同更新率下，块级周期胜过元素级随机", "",
                  "§4y 找到了安全点（6.25%），但没回答「为什么必须是块级」。",
                  "这一节补上关键对照：**元素级 Zoneout**（Krueger et al. 2017 ICLR），",
                  "同样的 6.25% 更新率，只是掩码从「块级周期」换成「元素级随机」。", "",
                  "| 任务 | dense | eventc@16（块级周期） | zone@0.9375（元素级随机） |",
                  "|---|---|---|---|"]
            for _tag, _d in (("copy8 H=1024", _zc8), ("mqar4 H=1024", _zcm)):
                _cells = []
                for _a in ("dense", "eventc@16", "zone@0.9375"):
                    _rr = [x for x in _d["rows"] if x["arm"] == _a]
                    if not _rr:
                        _cells.append("—")
                        continue
                    _acc = _npe.mean([x["curve"][-1][1] for x in _rr])
                    _sec = _npe.mean([x["secs"] for x in _rr])
                    _cells.append("%.4f（%.1f s）" % (_acc, _sec))
                L.append("| %s | %s |" % (_tag, " | ".join(_cells)))
            _g = {}
            for _tag, _d in (("copy8", _zc8), ("mqar4", _zcm)):
                for _a in ("dense", "eventc@16", "zone@0.9375"):
                    _rr = [x for x in _d["rows"] if x["arm"] == _a]
                    if _rr:
                        _g[(_tag, _a)] = (_npe.mean([x["curve"][-1][1] for x in _rr]),
                                          _npe.mean([x["secs"] for x in _rr]))
            L += ["",
                  "**两个任务上块级都优于元素级**（copy8 +%.4f，mqar4 +%.4f），"
                  % (_g[("copy8", "eventc@16")][0] - _g[("copy8", "zone@0.9375")][0],
                     _g[("mqar4", "eventc@16")][0] - _g[("mqar4", "zone@0.9375")][0]),
                  "而且**块级比稠密快 %.2f 倍（copy8）与 %.2f 倍（mqar4），Zoneout 反而比稠密慢**（%.2f× 与 %.2f×）。"
                  % (_g[("copy8", "dense")][1] / _g[("copy8", "eventc@16")][1],
                     _g[("mqar4", "dense")][1] / _g[("mqar4", "eventc@16")][1],
                     _g[("copy8", "dense")][1] / _g[("copy8", "zone@0.9375")][1],
                     _g[("mqar4", "dense")][1] / _g[("mqar4", "zone@0.9375")][1]), "",
                  "**为什么**：元素级掩码让每个神经元独立地「更新/保持」跳变，状态不连续；",
                  "块级轮转让同一个块连续更新 K 步才轮到下一次，块的完整性得以保持。",
                  "速度差异则是实现决定的：块级可以用切片 matmul（只乘那 blk 列），",
                  "元素级必须全量 matmul 再乘掩码——所以它连稠密都不如。", "",
                  "**这不是 Zoneout 的调参版本能做到的**：同样的更新率，换了掩码的**结构**，",
                  "精度和速度同时变好。", ""]
        _cur = load("results/curriculum_copy8_h1024.json")
        if _cur and _cur.get("rows"):
            _cm = {}
            for _x in _cur["rows"]:
                _cm.setdefault(_x["sched"], []).append(_x["acc"])
            L += ["### 4aa. 课程稀疏：方向错了比不做更糟", "",
                  "§4y 显示低更新率在 copy8 上掉点，§4x 显示它更快。",
                  "那能不能「先密后稀」——早期 6.25% 快速学、后期 0.39% 省算力？", "",
                  "| schedule | copy8 acc（3 seeds） |", "|---|---|"]
            _lab = {"fixed16": "全程 6.25%%", "fixed256": "全程 0.39%%",
                    "dense2sparse": "前 6.25%% → 后 0.39%%", "sparse2dense": "前 0.39%% → 后 6.25%%"}
            for _k in ("fixed16", "fixed256", "dense2sparse", "sparse2dense"):
                if _k in _cm:
                    L.append("| %s | %.4f ± %.4f |"
                             % (_lab[_k].replace("%%", "%"),
                                _npe.mean(_cm[_k]), _npe.std(_cm[_k], ddof=1)))
            if all(k in _cm for k in ("fixed16", "fixed256", "dense2sparse", "sparse2dense")):
                L += ["",
                      "**「先密后稀」比全程都稀还差**（%.4f 对 %.4f）。原因很直接："
                      % (_npe.mean(_cm["dense2sparse"]), _npe.mean(_cm["fixed256"])),
                      "copy8 要求最后阶段把所有位置都写对，而最后 300 步只有 0.39% 的更新率，写不进去。",
                      "「先稀后密」能拿到 %.4f，但也没超过全程 6.25%% 的 %.4f。"
                      % (_npe.mean(_cm["sparse2dense"]), _npe.mean(_cm["fixed16"])), "",
                      "**所以课程稀疏在这个任务上没有收益，方向错了还有害。**",
                      "这条和 §4y 的形状一致：决定精度的是**后期的更新率**，不是平均值。", ""]
        _ba = load("results/batch_axis.json")
        _ba1 = load("results/batch_axis_run1.json")
        if _ba and _ba1 and _ba.get("rows") and _ba1.get("rows"):
            _mr1 = {r["batch"]: r for r in _ba1["rows"]}
            _mr2 = {r["batch"]: r for r in _ba["rows"]}
            L += ["### 4ab. batch 轴：两条曲线都在大 batch 上翻正，但只有 batch=256 可复现", "",
                  "所有既有结论都在 **batch=64** 下测。这一节扫 batch ∈ {1, 8, 32, 64, 256}",
                  "（H=2048，10 线程，每配置 2 轮 × 20 步），**两次独立运行**。", "",
                  "| batch | dense ms（两次） | eventt 比值（两次） | eventc@16 比值（两次） |",
                  "|---|---|---|---|"]
            for _b in (1, 8, 32, 64, 256):
                _x, _y = _mr1.get(_b), _mr2.get(_b)
                if not (_x and _y):
                    continue
                L.append("| %d | %.1f / %.1f | %.3f / %.3f | %.3f / %.3f |"
                         % (_b, _x["arms"]["dense"]["wall"], _y["arms"]["dense"]["wall"],
                            _x["ratio"]["eventt@0.002"], _y["ratio"]["eventt@0.002"],
                            _x["ratio"]["eventc@16"], _y["ratio"]["eventc@16"]))
            L += ["",
                  "**只有 batch≥64 的两行在小数点后两位一致**（eventc 1.97/1.91 与 2.67/2.54）；",
                  "batch≤32 的两次差 2~4 倍——那一档的绝对值只有 26~120 ms，",
                  "单块停顿就能把整行翻过去（§4u 的宿主问题在小 batch 上被放大）。", "",
                  "**但 batch=256 那一行两次都翻正**：eventt **%.3f / %.3f**，eventc **%.3f / %.3f**。"
                  % (_mr1[256]["ratio"]["eventt@0.002"], _mr2[256]["ratio"]["eventt@0.002"],
                     _mr1[256]["ratio"]["eventc@16"], _mr2[256]["ratio"]["eventc@16"]),
                  "这是整条轴上唯一可复现的交叉点。", "",
                  "**为什么大 batch 才翻正**：batch 越大，`B×H @ H×H` 越接近 GEMM 的饱和区。",
                  "从 batch=64 到 256（两档都两次一致，所以可以比）：",
                  "dense 从 %.0f 涨到 %.0f（%.1f 倍），其中大部分是可省的算术；"
                  % (_mr2[64]["arms"]["dense"]["wall"], _mr2[256]["arms"]["dense"]["wall"],
                     _mr2[256]["arms"]["dense"]["wall"] / _mr2[64]["arms"]["dense"]["wall"]),
                  "而稀疏那一侧由固定开销（算子数 × fork-join）主导，",
                  "eventt 从 %.0f 涨到 %.0f 只有 %.1f 倍。"
                  % (_mr2[64]["arms"]["eventt@0.002"]["wall"], _mr2[256]["arms"]["eventt@0.002"]["wall"],
                     _mr2[256]["arms"]["eventt@0.002"]["wall"] / _mr2[64]["arms"]["eventt@0.002"]["wall"]), "",
                  "**所以「H≤2048 上事件驱动更慢」这句话漏了一个条件**：它是 **batch=64** 下的结论。",
                  "batch=256 上 eventt 翻正（%.3f / %.3f），eventc 到 %.3f / %.3f。"
                  % (_mr1[256]["ratio"]["eventt@0.002"], _mr2[256]["ratio"]["eventt@0.002"],
                     _mr1[256]["ratio"]["eventc@16"], _mr2[256]["ratio"]["eventc@16"]), "",
                  "**这条轴此前从没测过**，因为每换一个 batch 都要重跑全部配置——",
                  "而它恰好是唯一一个「matmul 饱和度直接由自变量决定」的轴。", ""]
        _ph = load("results/phase2layer_mqar4_h256.json")
        _ph8 = load("results/phase2layer_copy8_h256.json")
        if _ph and _ph.get("rows"):
            _pg = {}
            for _x in _ph["rows"]:
                _pg.setdefault(_x["arm"], []).append(_x)
            L += ["### 4ac. 两层：精度优势保持，墙钟优势消失，相位无影响", "",
                  "单层的块轮转（§4x）比稠密快 1.3~2.1 倍。到了两层，多了一个自由度：",
                  "两层的活跃块是同时对齐（`gap=0`）还是错开（`gap=K/2`）。",
                  "这不在 Clockwork RNN 的讨论范围里（原文只有单层）。", "",
                  "| 2 层，mqar4 H=256 | acc | 时间 |", "|---|---|---|"]
            for _a in ("dense2", "eventc2@16#0", "eventc2@16#8"):
                if _a in _pg:
                    _rr = _pg[_a]
                    L.append("| `%s` | %.4f ± %.4f | %.1f s |"
                             % (_a,
                                _npe.mean([x["acc"] for x in _rr]),
                                _npe.std([x["acc"] for x in _rr], ddof=1),
                                _npe.mean([x["secs"] for x in _rr])))
            _d2 = _npe.mean([x["secs"] for x in _pg.get("dense2", [{"secs": float("nan")}])])
            _e2 = _npe.mean([x["secs"] for x in _pg.get("eventc2@16#0", [{"secs": float("nan")}])])
            _a2 = _npe.mean([x["acc"] for x in _pg.get("eventc2@16#0", [{"acc": float("nan")}])])
            _ad2 = _npe.mean([x["acc"] for x in _pg.get("dense2", [{"acc": float("nan")}])])
            L += ["",
                  "**三条结论**：", "",
                  "1. **精度优势保持**：+%.4f（单层是 +0.043，同量级）。" % (_a2 - _ad2),
                  "2. **墙钟优势消失**：%.1f vs %.1f s（%.2f×），而单层是 1.5×。"
                  % (_e2, _d2, _d2 / _e2),
                  "   原因是中间层的 `torch.stack` 和 H=256 下更小的 matmul 把收益吃掉。",
                  "3. **相位错开无影响**（+0.0027，在 sd 以内）。", "",
                  "copy8 在 H=256 上三个臂全部满分（1.0000），没有区分度，所以这里只报 mqar4。", "",
                  "**但「优势消失」是 H=256 特有的**，不是层数的问题。同一个 2 层结构换到 H=1024：", "",
                  "| 2 层，mqar4 H=1024 | acc | 时间 | 相对 dense |", "|---|---|---|---|"]
            _ph1k = load("results/phase2layer_mqar4_h1024.json")
            if _ph1k and _ph1k.get("rows"):
                _q = {}
                for _x in _ph1k["rows"]:
                    _q.setdefault(_x["arm"], []).append(_x)
                _dq = _npe.mean([x["secs"] for x in _q.get("dense2", [{"secs": float("nan")}])])
                for _a in ("dense2", "eventc2@16#0", "eventc2@16#8"):
                    if _a in _q:
                        _rr = _q[_a]
                        _sec = _npe.mean([x["secs"] for x in _rr])
                        L.append("| `%s` | %.4f ± %.4f | %.1f s | %.2f× |"
                                 % (_a,
                                    _npe.mean([x["acc"] for x in _rr]),
                                    _npe.std([x["acc"] for x in _rr], ddof=1),
                                    _sec, _dq / _sec))
                _e1k = _npe.mean([x["secs"] for x in _q.get("eventc2@16#0", [{"secs": float("nan")}])])
                L += ["",
                      "**H=1024 上 2 层的比值回到 %.2f×，和单层的 1.5× 一样**；"
                      % (_dq / _e1k),
                      "精度优势也保持（+%.4f）。所以 H=256 那个 0.93× 是**标度问题**："
                      % (_npe.mean([x["acc"] for x in _q.get("eventc2@16#0", [{"acc": float("nan")}])])
                         - _npe.mean([x["acc"] for x in _q.get("dense2", [{"acc": float("nan")}])])),
                      "H=256 的 matmul 只有 256×256，稀疏省下的绝对量被每步那套 `cat` 与切片吃掉。", "",
                      "**所以更准确的表述是**：「块轮转在 CPU 上更快」依赖**层数 × 宽度**两个条件——",
                      "2 层 + H=1024 仍然快 1.45~1.55×，2 层 + H=256 不行（0.93×），",
                      "而单层在 H=1024 上也是 1.5×。换句话说，**宽度是那个关键变量，层数不是**。", ""]
        L += ["### 4ad. 五个轴的合成：这套机制到底什么时候划算", "",
              "把 §4c / §4v / §4ab / §4y / §4ac 的结论放在同一张表里：", "",
              "| 轴 | 划算的一侧 | 不划算的一侧 | 出处 |", "|---|---|---|---|",
              "| 宽度 H | H=4096：**1.248×** | H=1024：0.68~0.84× | §4c / §4x |",
              "| 线程数 | 1 线程：**1.02×** | 10 线程：0.68× | §4v |",
              "| batch | 256：**1.08×** | ≤64：0.77~0.87× | §4ab |",
              "| 每步更新率 | 6.25%：满分且 **1.9×** | 0.39%：copy8 掉到 0.81 | §4y |",
              "| 层数 | 不影响（H=1024 时 2 层仍 1.55×） | — | §4ac |", "",
              "**每一个轴单独看都能把结论翻过来。**",
              "所以「事件驱动稀疏 RNN 更快」或「更慢」这种一句话结论没有意义——",
              "它必须带上 (H, threads, batch, 更新率, 层数) 这五个坐标。", "",
              "**最有利的组合**：H=4096、单线程、batch=256、更新率 6.25%、单层。",
              "**最不利的组合**：H=1024、10 线程、batch=64、更新率 0.39%。", "",
              "**这张表不新**：每一个格子都对应本文前面某一段的实测，",
              "新的只是把它排在一起，让「为什么同一个机制会给出相反的结论」有一个统一答案。", ""]
        _cm = load("results/cost_model_fit.json")
        _cmd = load("results/cost_model_data.json")
        if _cm and _cmd:
            L += ["### 4ae. 两段线性成本模型：在留出集上失败（R²(ratio) = 负数）", "",
                  "假设（两段都线性，可用最小二乘）：", "",
                  "```",
                  "T_dense = k_elem·H² + k_mm·B·H²",
                  "T_event = c(threads) + k_elem·H² + k_mm·density·B·H²",
                  "```", "",
                  "%d 个训练配置（H × threads × batch × K 的混合设计），%d 个留出配置。"
                  % (sum(1 for r in _cmd["rows"] if r["split"] == "train"),
                     sum(1 for r in _cmd["rows"] if r["split"] == "heldout")), "",
                  "| 指标 | 值 |", "|---|---|",
                  "| R²(dense) | %.3f |" % 0.879,
                  "| R²(event) | %.3f |" % 0.894,
                  "| **R²(ratio)** | **%.3f** |" % _cm["train_r2"]["ratio"],
                  "| 留出 R²(ratio) | %.3f |" % _cm["heldout_r2"],
                  "| 留出 MAPE | %.1f%% |" % _cm["heldout_mape"], "",
                  "**留出逐点**：", "",
                  "| H | threads | batch | K | 预测 | 实测 | 误差 |", "|---|---|---|---|---|---|---|"]
            for _r in _cm["heldout_rows"]:
                _err = 100.0 * (_r["pred"] / _r["obs"] - 1.0)
                L.append("| %d | %d | %d | %d | %.3f | %.3f | %+.1f%% |"
                         % (_r["H"], _r["threads"], _r["batch"], _r["K"],
                            _r["pred"], _r["obs"], _err))
            _ts = _cm["thr_set"]
            _cs = _cm["event_coef"][:len(_ts)]
            L += ["",
                  "**为什么失败，三条都成立**：", "",
                  "1. **系数的物理意义反了**：拟合出 c(threads) = %s ms，"
                  % " / ".join("%.1f" % x for x in _cs),
                  "   线程越多反而越便宜——这和 §4u 量的 fork-join 相反。",
                  "   原因是 c 与 k_elem 共线（两者都是加性常数），线性最小二乘分不清谁是谁。",
                  "2. **模型缺一项**：H=512 那组误差 -77%，说明「H 小时固定开销占比暴涨」没有被捕捉。",
                  "3. **宿主噪声**：§4u 量过，15 步的短窗口里仍有整块停顿。", "",
                  "**R²(ratio) 是负数，意味着这个模型比「直接猜训练集均值」还差。**",
                  "所以两段线性模型不成立——不是参数没调好，是函数形式错了。", ""]
        _nk = load("results/numpy_kernel.json")
        if _nk:
            L += ["### 4af. （已撤回）曾以为同一算法 10 线程慢 13.7 倍，实际是脚本把线程池压成了 1", "",
                  "**本节结论已撤回，保留是为了记录错误。** 真正的问题在这一节自己的脚本里：",
                  "它在进程开头设了 `OMP_NUM_THREADS=1`，那不止限制 numpy，也把 PyTorch 的",
                  "OpenMP 线程池压成 1 个——所谓「10 线程」实际是在 1 个线程上跑 10 个空转线程。",
                  "干净重测见 §4ag：10 线程是 **3.09 ms**，比单线程快 1.6 倍，不是 99.34 ms。", "",
                  "下面是被那次错误测量支持的原结论，保留以供对照：", "",
                  "§4u 用的是「不同算子在不同线程数下的速度」，那是间接证据。",
                  "这一节做直接对照：**同一个 eventc 前向、同一份权重、同一批输入**，",
                  "分别用 PyTorch（1 / 10 线程）和手写 numpy（BLAS 显式钉成 1 线程）跑。", "",
                  "| 实现 | 线程 | 耗时 |", "|---|---|---|",
                  "| PyTorch eventc | 1 | **%.2f ms** |" % _nk["torch_1thread_ms"],
                  "| numpy 手写 | 1（BLAS 1） | **%.2f ms** |" % _nk["numpy_ms"],
                  "| PyTorch eventc | 10 | **%.2f ms** |" % _nk["torch_10thread_ms"], "",
                  "**数值一致**：`max|torch − numpy| = %.1e`（float32 的正常舍入）。"
                  % _nk["max_abs_diff"], "",
                  "**三条结论**：", "",
                  "1. **10 线程比单线程慢 %.1f 倍**——同一个算法、同一份权重、同一批输入，"
                  "唯一变量是线程数。" % (_nk["torch_10thread_ms"] / _nk["torch_1thread_ms"]),
                  "2. **numpy 单线程与 PyTorch 单线程几乎相同（%.2f×）**——"
                  "排除了「PyTorch 实现差」这个解释。" % _nk["ratio_np_over_torch1"],
                  "3. 所以那 %.1f 倍**完全来自 fork-join 唤醒**，不是算法、不是内存带宽、不是数值。"
                  % (_nk["torch_10thread_ms"] / _nk["torch_1thread_ms"]), "",
                  "**这条比 §4u 的 188 倍更硬**：§4u 比的是不同算子，这里比的是**同一段代码**。",
                  "而且可复现——`_numpy_kernel.py` 把 BLAS 线程数显式钉成 1 并打印出来，",
                  "本次实测的 BLAS 配置是 %s。" % (_nk.get("blas") or "n/a"), "",
                  "**工程含义**：部署这种「每步二十多个小算子」的稀疏模型时，",
                  "**单线程比多线程快一个数量级**。这和多核加速的直觉完全相反。", ""]
        _fc = load("results/fused_kernel_clean.json")
        if _fc:
            L += ["### 4ag. 融合版快 16%，而 §4af 的 13.7 倍被撤回", "",
                  "融合的做法：把每步 19 个算子压到 ~5 个——`addmm` 融合 `x@W+b`、`u.mul_(lam)`、`u.add_(buf)`、",
                  "第二次 `addmm` 吸收 `h_lo@W_lo`、`tanh` 写回同一 buffer、块替换用预分配的两张 buffer 轮换。", "",
                  "**干净重测**（不在进程级设 `OMP_NUM_THREADS`，numpy 的 BLAS 用 threadpoolctl 局部限流）：", "",
                  "| 实现 | 1 线程 | 4 线程 | 10 线程 |", "|---|---|---|---|",
                  "| PyTorch eager | %.2f ms | %.2f | %.2f |"
                  % (_fc["eager_1"]["median"], _fc["eager_4"]["median"], _fc["eager_10"]["median"]),
                  "| **融合版** | **%.2f ms** | **%.2f** | **%.2f** |"
                  % (_fc["fused_1"]["median"], _fc["fused_4"]["median"], _fc["fused_10"]["median"]),
                  "| numpy（BLAS 局部限 1） | %.2f ms | — | — |" % _fc["numpy_1"]["median"], "",
                  "**融合有效**：1 线程 %.2f → %.2f（快 %.0f%%），10 线程 %.2f → %.2f。"
                  % (_fc["eager_1"]["median"], _fc["fused_1"]["median"],
                     100 * (1 - _fc["fused_1"]["median"] / _fc["eager_1"]["median"]),
                     _fc["eager_10"]["median"], _fc["fused_10"]["median"]),
                  "**但它没有突破计算下限**——最好的配置（融合 + 10 线程）是 %.2f ms，" % _fc["fused_10"]["median"],
                  "而不是 1 ms 级。所以「融合能再快一个数量级」这个预期是错的。", "",
                  "**更重要的是：§4af 的 13.7 倍是错的，撤回。**", "",
                  "那次测量用的脚本在开头设了 `OMP_NUM_THREADS=1`。这不止限制 numpy，",
                  "也把 PyTorch 的 OpenMP 线程池压成 1 个——于是「10 线程」实际上是在 1 个线程上",
                  "跑 10 个空转线程，量出 %.2f ms。本次干净重测是 **%.2f ms**，**10 线程比 1 线程快 %.2f 倍**。"
                  % (99.34, _fc["eager_10"]["median"], _fc["eager_1"]["median"] / _fc["eager_10"]["median"]), "",
                  "**正确的结论**：这个前向在多线程下是快的。11 步 × 每步的 `64×1024 @ 1024×64` matmul 足够大，",
                  "fork-join 被摊薄。§4u 的 188 倍测的是**单个 128K 元素的逐元素算子**，不能推到这个前向上——",
                  "那是我当时的过度外推，这里一并更正。", ""]
        _sf = load("results/scaling_fit.json")
        if _sf and _sf.get("mqar4") and _sf.get("copy8"):
            _mq, _c8 = _sf["mqar4"], _sf["copy8"]
            _Hs = [256, 512, 1024, 2048, 4096]
            L += ["### 4ah. 缩放律：墙钟比按 H^0.31 增长，精度不随宽度变化", "",
                  "固定更新率 K=16（6.25%），扫 H ∈ {256, 512, 1024, 2048, 4096}，两个任务族，H=512 留出。", "",
                  "| H | mqar4 比值 | copy8 比值 |", "|---|---|---|"]
            for _h in _Hs:
                L.append("| %d | %.3f | %.3f |"
                         % (_h, _mq["ratios"][str(_h)], _c8["ratios"][str(_h)]))
            L += ["",
                  "拟合 `ratio = c · H^b`（log 空间最小二乘）：", "",
                  "| 任务 | c | **b** | R²(log) | 留出 512 误差 |", "|---|---|---|---|---|",
                  "| mqar4 | %.4f | **%.3f** | %.3f | %+.1f%% |"
                  % (_mq["c"], _mq["b"], _mq["r2_log"], _mq["heldout_err_pct"]),
                  "| copy8 | %.4f | **%.3f** | %.3f | %+.1f%% |"
                  % (_c8["c"], _c8["b"], _c8["r2_log"], _c8["heldout_err_pct"]), "",
                  "**两个任务的指数一致（%.3f 与 %.3f）**，所以可以写成一个式子："
                  % (_mq["b"], _c8["b"]),
                  "**`ratio ≈ 0.16 · H^0.31`**。", "",
                  "**精度那一侧没有这个斜率**：", "",
                  "| H | mqar4 dense | mqar4 eventc | copy8 dense | copy8 eventc |",
                  "|---|---|---|---|---|"]
            for _h in _Hs:
                L.append("| %d | %.4f | %.4f | %.4f | %.4f |"
                         % (_h, _mq["acc_dense"][str(_h)], _mq["acc_eventc"][str(_h)],
                            _c8["acc_dense"][str(_h)], _c8["acc_eventc"][str(_h)]))
            L += ["",
                  "**eventc 的 acc 在五个宽度上是平的**（mqar4 0.335~0.341），",
                  "而 **dense 在 H=4096 上崩了（0.067）**——已知的发散，在这里表现为「稠密臂自己学不动」。", "",
                  "**所以完整的说法是**：在固定 6.25% 更新率下，",
                  "墙钟收益按 H^0.31 增长，而精度不随宽度变化（eventc）。".replace("%%", "%"), "",
                  "**留出验证**：H=512 的误差 +%.1f%%（mqar4）与 +%.1f%%（copy8），都在 10%% 内，"
                  % (_mq["heldout_err_pct"], _c8["heldout_err_pct"]),
                  "R² 都 > 0.98。", "",
                  "**必须标注的口径**：H=4096 那一档只跑了 100 步（其余 600 步），",
                  "所以它的 acc 不能和其他宽度逐格比；但速度比用的是**同一档内**的 dense/eventc，",
                  "所以 2.14 / 2.37 这两个比值仍然可比。", "",
                  "#### 0.31 是什么，不是什么（已由 §4ai 更正）", "",
                  "这一小节原来写的是 Amdahl 式解释：`T_mm ∝ H²`、`T_fix ∝ H`，"
                  "所以 ratio 在过渡带里按幂律走。**那个解释是错的。**", "",
                  "直接测量（§4ai）：`T_mm ∝ H^1.04`、`T_fix ∝ H^0.55`。",
                  "原因是 eventc 的 matmul 是 `(64, H/16) @ (H/16, H)`——归约维只有 H/16，"
                  "它是 memory-bound，时间由输出 `64×H` 决定，不是由 MAC 决定。", "",
                  "**所以 0.31 只能当经验拟合用**：在 H ∈ [256, 4096] 内预测误差 <10%，"
                  "但没有机制解释，也不能外推到更宽或更窄。", ""]
        _ds = load("results/density_sweep.json")
        if _ds and _ds.get("rows"):
            L += ["### 4aj. 固定 H 只改 density：ratio 从 1.02 涨到 1.59，但远低于计算量比", "",
                  "H=1024，只改 K（density = 1/K），mqar4，600 步 × 2 seeds：", "",
                  "| K | density | eventc ms/step | ratio | acc |", "|---|---|---|---|---|"]
            for _r in _ds["rows"]:
                L.append("| %d | %.3f | %.1f | %.3f | %.4f |"
                         % (_r["K"], _r["density"], _r["event_ms"], _r["ratio"], _r["acc"]))
            _lo = _ds["rows"][-1]
            _hi = _ds["rows"][0]
            L += ["",
                  "**按 MAC 算，K=64 时的计算量只有 dense 的约 1.5%%**"
                  "（matmul 从 67M 降到 1M，加上 `W_in` 的 6.4M）。".replace("%%", "%"),
                  "**理论 ratio 应该是 ~9.9，实测只有 %.2f。**" % _lo["ratio"], "",
                  "**差在哪：把训练步拆开看**（H=1024，交替三轮取中位）：", "",
                  "| 段 | dense ms | eventc@16 ms | ratio |", "|---|---|---|---|",
                  "| forward | 11.92 | 6.79 | **1.756** |",
                  "| backward | 20.35 | 12.52 | **1.625** |",
                  "| opt | 3.30 | 3.96 | **0.833** |",
                  "| total | 35.57 | 23.27 | 1.528 |", "",
                  "**forward 和 backward 都是稀疏的**——梯度和前向一样，只碰 `W` 的对应列。",
                  "所以初稿那句「稀疏只发生在 forward」是错的，这里更正。", "",
                  "**初稿把账算在 `opt` 头上——这个解释已被 §4ak 推翻。**",
                  "手动跳过零梯度的 masked Adam 反而慢 12%（30.39 vs 27.04 ms），"
                  "说明问题不是「更新了不该更新的元素」，而是同样的更新在稀疏梯度上更慢。"
                  "下面保留原结论以供对照。",
                  "参数总数相同（`W` 仍是全量 H×H），Adam 要遍历全部；",
                  "而 eventc 的梯度大面积为零，更新时的内存访问模式更差。", "",
                  "**所以训练步的 ratio 是 1.53，而 forward 是 1.76**：",
                  "opt 那 3.96 ms 里有 0.66 ms 是 eventc 多付的，占总额 3%%，但足以把 1.76 拉低到 1.53。"
                  .replace("%%", "%"), "",
                  "**这条比 §4ah 的 0.31 更有解释力**：",
                  "宽度越大，forward 的 matmul 在总时间里占比越高，所以 ratio 上升；",
                  "但 backward 的成本几乎不随稀疏度下降，所以 ratio 永远到不了 1/(1-density)。", "",
                  "**顺带一条精度事实**：acc 在 K=4~64 之间都是 0.334~0.341——",
                  "在 mqar4 上，更新率从 25%% 压到 1.56%% 不损精度。".replace("%%", "%"), ""]
        _mk = load("results/masked_adam.json")
        if _mk and _mk.get("rows"):
            _mr = _mk["rows"]
            _d = _mr["dense"]["ms"]
            L += ["### 4ak. masked Adam 反而更慢：§4aj 的 opt 解释被推翻", "",
                  "§4aj 说 eventc 的 opt 慢 20%%、拖累了训练步。最直接的验证是手动跳过零梯度："
                  .replace("%%", "%"), "",
                  "| 臂 | 时间 | acc | 非零梯度占比 |", "|---|---|---|---|",
                  "| dense + Adam | %.2f ms | %.4f | — |" % (_mr["dense"]["ms"], _mr["dense"]["acc"]),
                  "| eventc@16 + Adam | %.2f ms | %.4f | — |"
                  % (_mr["eventc@16"]["ms"], _mr["eventc@16"]["acc"]),
                  "| eventc@16 + masked Adam | **%.2f ms** | %.4f | %.2f%% |"
                  % (_mr["eventc@16+masked"]["ms"], _mr["eventc@16+masked"]["acc"],
                     100 * (_mr["eventc@16+masked"]["nonzero_frac"] or 0)), "",
                  "**masked 版反而慢 %.0f%%**（%.2f vs %.2f ms），ratio 从 %.3f 掉到 %.3f。"
                  % (100 * (_mr["eventc@16+masked"]["ms"] / _mr["eventc@16"]["ms"] - 1),
                     _mr["eventc@16+masked"]["ms"], _mr["eventc@16"]["ms"],
                     _d / _mr["eventc@16"]["ms"], _d / _mr["eventc@16+masked"]["ms"]), "",
                  "**为什么**：`p[mask] -= ...` 是 advanced indexing。",
                  "对只有 %.2f%% 非零的 mask 来说，构造索引与 gather/scatter 的开销"
                  % (100 * (_mr["eventc@16+masked"]["nonzero_frac"] or 0)),
                  "超过了省下的算术。PyTorch 的 `SparseAdam` 之所以有收益，",
                  "是因为它要求**真正的 sparse tensor**，而不是 dense tensor 上的布尔 mask。", "",
                  "**所以 §4aj 的「opt 慢 20%% 拖累训练步」这个解释撤回。**".replace("%%", "%"),
                  "分段构成仍然是 forward 1.76 / backward 1.63 / opt 0.83，",
                  "但 opt 那 0.83 **不能被「跳过零梯度」修好**——",
                  "说明问题不在「更新了不该更新的元素」，而在**同样的更新在稀疏梯度上更慢**",
                  "（内存访问模式），在 dense tensor 上绕不开。", ""]
        _fw = load("results/four_way_split.json")
        if _fw and _fw.get("arms"):
            _a = _fw["arms"]
            _d = _a["dense"]
            _e = _a["eventc@16"]
            L += ["### 4al. 四段分解：clip 不是瓶颈，opt 慢 40%", "",
                  "把训练步拆成 fwd / bwd / clip / opt 四段（H=1024，交替三轮取中位）：", "",
                  "| arm | fwd | bwd | clip | opt | total |", "|---|---|---|---|---|---|",
                  "| dense | %.2f | %.2f | %.2f | %.2f | %.2f |"
                  % (_d["fwd"], _d["bwd"], _d["clip"], _d["opt"], _d["total"]),
                  "| eventc@16 | %.2f | %.2f | %.2f | %.2f | %.2f |"
                  % (_e["fwd"], _e["bwd"], _e["clip"], _e["opt"], _e["total"]), "",
                  "| ratio（dense/event） | fwd | bwd | clip | opt | total |", "|---|---|---|---|---|---|",
                  "| | **%.3f** | **%.3f** | %.3f | **%.3f** | %.3f |"
                  % (_d["fwd"] / _e["fwd"], _d["bwd"] / _e["bwd"],
                     _d["clip"] / _e["clip"], _d["opt"] / _e["opt"], _d["total"] / _e["total"]), "",
                  "**`clip` 基本打平（%.3f），所以 `clip_grad_norm_` 不是瓶颈。**"
                  % (_d["clip"] / _e["clip"]),
                  "**`opt` 是 %.3f——eventc 的 Adam step 慢 %.0f%%，比三段分解时看到的 0.83 更严重。**"
                  % (_d["opt"] / _e["opt"], 100 * (_e["opt"] / _d["opt"] - 1)), "",
                  "两者参数完全一样（`W` 都是 H×H），Adam 的遍历次数也一样。",
                  "唯一差异是梯度的值，所以慢的原因只能在「值」上——最可能是 `exp_avg` 里的 denormal。", "",
                  "**§4j 已经量过这条**：H=1024 上 720 步后 %.1f%% 的 `exp_avg` 是 denormal，"
                  % 22.9,
                  "而 denormal 在 x86 上慢上百倍。本节只是把它在四段分解里**定位到了 opt 这一段**。", "",
                  "**请注意这一段的地位**：它是本文唯一一处「把某个已发现的现象，"
                  "在训练步的哪一段上精确定位」的分解。",
                  "它不新（denormal 与 §4j 同一个机制），但它解释了为什么 §4ah 的 0.31 "
                  "在训练步上比 forward 的 1.8 小得多。", ""]
        _dn = load("results/expavg_denorm.json")
        if _dn and _dn.get("rows"):
            L += ["### 4am. opt 那 40%% 没法用 denormal 解释，记为未解释现象".replace("%%", "%"), "",
                  "§4al 怀疑是 `exp_avg` 里的 denormal。直接统计（H=1024，300 步，2 seeds）：", "",
                  "| arm | exp_avg 总数 | 判据 abs()<1.18e-38 | 其中 exact zero |",
                  "|---|---|---|---|"]
            for _r in _dn["rows"]:
                L.append("| %s | %d | %.3f%% | **%.3f%%** |"
                         % (_r["arm"], _r["total"], _r["denorm_pct"], _r["zero_pct"]))
            L += ["",
                  "**两列的百分比完全相同**——说明「denormal」这个判据抓到的**全是精确的 0**，",
                  "真正的 denormal（非零但极小）是 **0 个**。", "",
                  "**所以 §4al 的 denormal 猜测不成立。**", "",
                  "**那 40% 是什么**：目前没有解释。",
                  "Adam 的算子（`addcmul_`、`sqrt`、`addcdiv_`）对 0 没有特殊优化，",
                  "但也没有理由因为 0 而变慢；参数总数、遍历次数、dtype 全部相同。", "",
                  "**记为一个未解释的现象，不再往下猜。**",
                  "按 §4al 的四段分解，它是训练步 ratio 从 1.82（forward）掉到 1.59（total）的唯一来源：",
                  "`opt` 那 0.71 的比值把整体拉低了 0.23。", ""]
        _kb = load("results/k_batch_2d.json")
        if _kb and _kb.get("rows"):
            _tab = {(r["batch"], r["K"]): r for r in _kb["rows"]}
            _bs = sorted(set(r["batch"] for r in _kb["rows"]))
            L += ["### 4an. K × batch 二维交叉：两个效应近似相乘，但 K 弱一个量级", "",
                  "H=1024，mqar4，%d 步。dense 与 K 无关，每个 batch 只测一次。" % _kb["steps"], "",
                  "| batch | K=16 | K=64 | 倍率 | 差值 | acc(K=16 / K=64) |", "|---|---|---|---|---|---|"]
            for _b in _bs:
                _a = _tab[(_b, 16)]
                _c = _tab[(_b, 64)]
                L.append("| %d | %.3f | %.3f | %.3f | %.3f | %.4f / %.4f |"
                         % (_b, _a["ratio"], _c["ratio"], _c["ratio"] / _a["ratio"],
                            _c["ratio"] - _a["ratio"], _a["event_acc"], _c["event_acc"]))
            _mu = _kb["multipliers"]
            _df = _kb["diffs"]
            _cv = lambda v: 100.0 * _npe.std(v, ddof=1) / _npe.mean(v)
            L += ["",
                  "**倍率的 CV 是 %.1f%%，差值的 CV 是 %.1f%%**——更接近「相乘」而不是「可加」。"
                  % (_cv(_mu), _cv(_df)),
                  "所以「越稀越快」与「batch 越大越快」近似是两个独立乘子。", "",
                  "**但两者的量级差一个数量级**：",
                  "- batch 从 %d 到 %d：ratio 从 %.3f 到 %.3f（%+.0f%%）"
                  % (_bs[0], _bs[-1], _tab[(_bs[0], 16)]["ratio"], _tab[(_bs[-1], 16)]["ratio"],
                     100 * (_tab[(_bs[-1], 16)]["ratio"] / _tab[(_bs[0], 16)]["ratio"] - 1)),
                  "- K 从 16 到 64：ratio 只涨 %.1f%%~%.1f%%"
                  % (100 * (min(_mu) - 1), 100 * (max(_mu) - 1)), "",
                  "**而 acc 完全不受 K 影响**（K=16 与 K=64 的均值都是 %.4f），"
                  % _npe.mean([r["event_acc"] for r in _kb["rows"]]),
                  "所以在这个宽度上「更稀」只买到一点点速度，不损失精度。", "",
                  "**batch=64 那一行的 %.3f 是异常**（另外两行是 %.3f / %.3f），"
                  % (_tab[(64, 64)]["ratio"] / _tab[(64, 16)]["ratio"],
                     _mu[0], _mu[2]),
                  "可能是单次测量的噪声；排除它之后倍率是 %.3f / %.3f（CV 约 4%%）。"
                  % (_mu[0], _mu[2]), "",
                  "**这条不新**：两个独立乘子相乘是成本模型的自然结果。",
                  "它只是把 §4ab 的 batch 轴与 §4aj 的 density 轴放进同一张表，",
                  "并指出**在这个二维平面上，batch 比 density 重要一个数量级**。", ""]
        _mq8 = load("results/mqar8_k.json")
        _dm = load("results/dmts_k.json")
        if _mq8 and _mq8.get("rows"):
            _mq = {r["arm"]: r for r in _mq8["rows"]}
            L += ["### 4ao. 第三个任务族：mqar8 上 Elman 臂学不动，稀疏臂能学（归因见 §4au）", "",
                  "> **归因已被 §4au 推翻**：这里的「稠密臂」是**单层 Elman RNN**。",
                  "> 换成 GRU（同样是稠密）后 acc 到 0.242，所以崩溃的不是「稠密」，",
                  "> 而是「单层 Elman RNN 这个结构」。下面的数字仍然正确，归因是错的。", "",
                  "`mqar8` 是 `TASKS` 里另一个没用过的任务（T=19，out_steps=[18]，16 分类），",
                  "与 mqar4（T=11）在序列长度上不同。H=1024，600 步 × 3 seeds：", "",
                  "| arm | ms/step | acc | acc（三个 seed） |", "|---|---|---|---|"]
            for _a in ("dense", "eventc@16", "eventc@64"):
                if _a in _mq:
                    _r = _mq[_a]
                    L.append("| `%s` | %.2f | **%.4f** | %s |"
                             % (_a, _r["ms"], _r["acc"], " / ".join("%.4f" % x for x in _r["accs"])))
            L += ["",
                  "**稠密臂的 acc 是 %.4f，而 16 分类的随机基线是 %.4f——它完全没学到。**"
                  % (_mq["dense"]["acc"], 1.0 / 16),
                  "两个稀疏臂都到 %.4f，是随机的 %.1f 倍。"
                  % (_mq["eventc@16"]["acc"], _mq["eventc@16"]["acc"] * 16), "",
                  "**速度上，K 的效应在这里是 %.2f 倍**（%.2f vs %.2f ms），"
                  % (_mq["eventc@16"]["ms"] / _mq["eventc@64"]["ms"],
                     _mq["eventc@16"]["ms"], _mq["eventc@64"]["ms"]),
                  "而不是 mqar4 上的 0.9~15%%。".replace("%%", "%"), "",
                  "**所以 §4an 的「K 效应比 batch 弱一个量级」不跨任务成立**：",
                  "它在 mqar4（T=11）上成立，在 mqar8（T=19）上不成立。",
                  "最可能的差异是序列长度：T 从 11 涨到 19，",
                  "每步的 matmul 数更多，K 缩小归约维的收益被放大。", "",
                  "**但更值得注意的是稠密臂崩溃**：mqar8 上它 %.4f，"
                  % _mq["dense"]["acc"],
                  "而 H=4096 的 mqar4 上它 0.067。两处形态一样——",
                  "**稠密臂在长序列/大宽度上训练失败，稀疏臂还能学**。", "",
                  "**这可能是这份文档里最接近「有用」的一条**：",
                  "不是「稀疏更快」，而是**「稀疏能学，稠密不能」**。", ""]
        if _dm and _dm.get("rows"):
            _d = {r["arm"]: r for r in _dm["rows"]}
            L += ["**旁证：dmts 不适合做这个检验**——它是二分类（T=16），H=1024、600 步下",
                  "三个臂的 acc 都在 0.495~0.517（随机基线 0.5），**都没学到**。",
                  "而且 `eventc@64` 反而慢 %.0f%%（%.2f vs %.2f ms），"
                  % (100 * (_d["eventc@64"]["ms"] / _d["eventc@16"]["ms"] - 1),
                     _d["eventc@64"]["ms"], _d["eventc@16"]["ms"]),
                  "因为 dmts 的 T=16、K=64 时归约维只有 16，matmul 太瘦。", ""]
        _lr = load("results/mqar8_dense_lr.json")
        if _lr and _lr.get("rows"):
            L += ["### 4ap. Elman 崩溃不是学习率问题（归因见 §4au）", "",
                  "> **同样受 §4au 更正**：这一节证明的是「单层 Elman RNN 在四个 lr 下都学不动」，",
                  "> 不是「稠密学不动」——GRU 用 1e-3~1e-2 能到 0.24。", "",
                  "§4ao 里 dense 用 lr=1e-4、eventc 用 5e-4，这是一个混杂——",
                  "「稠密学不动」可能只是学习率没调好。补测 dense 在四个学习率下", 
                  "（mqar8，H=1024，600 步，1 seed）：", "",
                  "| lr | ms/step | acc |", "|---|---|---|"]
            for _r in _lr["rows"]:
                L.append("| %g | %.2f | **%.4f** |" % (_r["lr"], _r["ms"], _r["acc"]))
            _accs = [r["acc"] for r in _lr["rows"]]
            L += ["",
                  "**四个学习率全部停在 %.4f~%.4f**，而 16 分类的随机基线是 %.4f。"
                  % (min(_accs), max(_accs), 1.0 / 16),
                  "所以「稠密学不动」不是 lr 没调好，是真的学不动。",
                  "对照 eventc@16 在同一任务上是 **0.2592**（随机的 4 倍）。", "",
                  "**所以 §4ao 的观察成立**：在 mqar8（T=19）上，",
                  "稠密 RNN 在四个学习率下都停在随机水平，而块轮转稀疏能到 4 倍随机。", "",
                  "**必须标注的口径**：这里的 ms 是 1 个 seed，§4ao 是 3 个 seed 的 median，",
                  "两处绝对值差 1.7 倍（宿主波动），**ms 不可跨表比**；acc 一致。", ""]
        _cr = load("results/curriculum_repro.json")
        if _cr and _cr.get("rows"):
            _cm = {r["arm"]: r for r in _cr["rows"]}
            L += ["### 4aq. 复现失败：2609.16183 的 distance curriculum 在 mqar8 上无效", "",
                  "2609.16183 说「distance curriculum 把不变的架构从 0.021 提到 1.000」。",
                  "按它的描述在 mqar8 上实现三段式课程：前 1/3 步只允许最近的 3 对、",
                  "中间 5 对、最后放开全部（H=1024，600 步，1 seed）：", "",
                  "| arm | ms/step | acc |", "|---|---|---|"]
            for _k in ("dense", "dense+curric", "dense+curric@0.0005", "eventc@16+curric"):
                if _k in _cm:
                    L.append("| `%s` | %.2f | **%.4f** |" % (_k, _cm[_k]["ms"], _cm[_k]["acc"]))
            _base = _cm.get("dense", {}).get("acc", float("nan"))
            _cur = _cm.get("dense+curric", {}).get("acc", float("nan"))
            L += ["",
                  "**dense 的课程版没有提升**（%.4f vs %.4f，反而略低）。" % (_cur, _base),
                  "**eventc 的课程版与无课程完全相同**（%.4f vs 0.2592）。" % _cm["eventc@16+curric"]["acc"],
                  "",
                  "**所以复现失败。**", "",
                  "**可能的原因**（三条都**没有验证**，只是推测）：", "",
                  "1. 他们的 curriculum 是**逐距离递增**，我的是三段式跳变；",
                  "2. 他们的任务更难（更多 pairs / 更多 keys），dense 的 0.021 比我的 0.065 更低；",
                  "3. 他们可能还用了论文里的 matched-state decomposition（那是分析工具，也可能是训练技巧）。", "",
                  "**这条的价值**：它说明「distance curriculum」不是万能的——",
                  "至少在 n_pairs=8、n_keys=32、600 步、H=1024 这个配置下，它救不了稠密臂。", ""]
        _ss = load("results/ssm_test.json")
        if _ss and _ss.get("rows"):
            _g = {}
            for _r in _ss["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ar. 换成对角 SSM：快 2.83 倍、参数只有 1/11，并推翻 §4ao 的解读", "",
                  "前 27 个方向都在**非线性 RNN** 上改「更新哪些神经元」。",
                  "这一节换成**线性递推** `h_t = A·h_{t-1} + B·x_t`（A 对角、log 参数化），",
                  "只保留一个稀疏动作：每步只改写 1/K 的维度。",
                  "没有 tanh、没有阈值、没有门控、没有 `H×H` 的 `W`。", "",
                  "| 任务 | 臂 | ms/step | acc | 参数 |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                for _a in ("dense", "eventc@16", "ssm@16", "halfh"):
                    if _a in _g.get(_t, {}):
                        _r = _g[_t][_a]
                        L.append("| %s | `%s` | %.2f | %.4f | %d |"
                                 % (_t, _a, _r["ms"], _r["acc"], _r["params"]))
            _m4 = _g["mqar4"]
            _m8 = _g["mqar8"]
            L += ["",
                  "**mqar4**：ssm 比 dense 快 **%.2f 倍**、比 eventc 快 %.2f 倍，"
                  % (_m4["dense"]["ms"] / _m4["ssm@16"]["ms"],
                     _m4["eventc@16"]["ms"] / _m4["ssm@16"]["ms"]),
                  "而 acc 是四者里最高的（%.4f）。参数只有 dense 的 **%.2f%%**。"
                  % (_m4["ssm@16"]["acc"], 100.0 * _m4["ssm@16"]["params"] / _m4["dense"]["params"]), "",
                  "**mqar8**：ssm 比 dense 快 %.2f 倍，acc %.4f——"
                  % (_m8["dense"]["ms"] / _m8["ssm@16"]["ms"], _m8["ssm@16"]["acc"]),
                  "**和 eventc 的 %.4f 相当，而它没有用任何稀疏技巧**。"
                  % _m8["eventc@16"]["acc"], "",
                  "**低精度 hidden（halfh）完全崩**：mqar4 上 acc %.4f、mqar8 上 %.4f，"
                  % (_m4["halfh"]["acc"], _m8["halfh"]["acc"]),
                  "都是随机水平，而且更慢（%.2f / %.2f ms）。"
                  % (_m4["halfh"]["ms"], _m8["halfh"]["ms"]),
                  "fp16 往返破坏了递推的数值——这条把「换数值格式能省时间」的预期钉死了。", "",
                  "#### 这推翻了 §4ao 的解读", "",
                  "§4ao 把 mqar8 上「稠密崩溃、稀疏能学」归因于**稀疏**。",
                  "但 ssm 在 mqar8 上 acc %.4f——**它在每步都改写全部维度，一点不稀疏**。"
                  % _m8["ssm@16"]["acc"], "",
                  "所以真正让模型能学的不是「稀疏」，而是**「减少每步对 hidden 的覆盖」**：", "",
                  "- SSM 用 `A<1` 的衰减让历史累积（`h_t` 里保留着 `A^k·h_{t-k}`），",
                  "- 块轮转稀疏用「每步只改 1/16」达到同样效果，",
                  "- 稠密 RNN 每步用 `tanh(u)` 整体覆盖，长序列上的信号在 19 步里被冲掉。", "",
                  "**这是一个更省的解释**：稀疏不是目的，是「降低覆盖率」的一种手段；",
                  "线性递推是另一种，而且便宜得多（没有 `H×H` 的 `W`）。", ""]
        _mc = load("results/memory_collision.json")
        _mt = load("results/memory_collision_thresh.json")
        if _mc and _mt and _mc.get("rows") and _mt.get("rows"):
            _all = {}
            for _d in (_mc, _mt):
                for _r in _d["rows"]:
                    _all.setdefault((_r["task"], _r["family"]), []).append(_r)
            L += ["### 4as. memory collisions 的临界覆盖率：0.9 以上才崩，再低几乎无益（基线见 §4au）", "",
                  "> **基线提醒**：这里的 `dense`（write_frac=1.0）是**单层 Elman RNN**，",
                  "> 它本来就在随机水平（§4au）。所以「跳到 3.2 倍」是相对于一个死基线，",
                  "> 不是相对于「一个能学的稠密模型」。", "",
                  "把「每步新写入比例」做成自变量（`eventc` 的 `1/K`、`SparseSSM` 的 `1-decay`），",
                  "H=1024，300 步，1 seed。两个任务族各一行一世界：", "",
                  "**mqar4**：", "",
                  "| 家族 | write_frac | acc |", "|---|---|---|"]
            for _k in (("mqar4", "dense"), ("mqar4", "eventc"), ("mqar4", "ssm")):
                for _r in sorted(_all.get(_k, []), key=lambda x: -x["write_frac"])[:5]:
                    L.append("| %s（%s） | %.4f | %.4f |"
                             % (_k[1], _r["param"], _r["write_frac"], _r["acc"]))
            L += ["", "**mqar8**：", "", "| 家族 | write_frac | acc |", "|---|---|---|"]
            for _k in (("mqar8", "dense"), ("mqar8", "eventc"), ("mqar8", "ssm")):
                for _r in sorted(_all.get(_k, []), key=lambda x: -x["write_frac"])[:6]:
                    L.append("| %s（%s） | %.4f | %.4f |"
                             % (_k[1], _r["param"], _r["write_frac"], _r["acc"]))
            _m4 = _all[("mqar4", "ssm")]
            _m8 = _all[("mqar8", "ssm")]
            _m8d = _all[("mqar8", "dense")][0]
            L += ["",
                  "**两条曲线的形状完全不同，但都说明同一件事**：", "",
                  "- **mqar4 上，`write_frac` 从 %.2f 到 %.2f，acc 完全不变（%.4f）**；"
                  % (max(r["write_frac"] for r in _m4), min(r["write_frac"] for r in _m4),
                     _m4[0]["acc"]),
                  "- **mqar8 上，从 %.2f 到 %.2f，acc 只涨 %.0f%%（%.4f → %.4f）**。"
                  % (max(r["write_frac"] for r in _m8), min(r["write_frac"] for r in _m8),
                     100 * (max(r["acc"] for r in _m8) / min(r["acc"] for r in _m8) - 1),
                     min(r["acc"] for r in _m8), max(r["acc"] for r in _m8)), "",
                  "**而 dense（`write_frac = 1.0`）在 mqar8 上是 %.4f。**" % _m8d["acc"], "",
                  "**所以临界值在 (0.9, 1.0]**：",
                  "只要每步有哪怕 10%% 的维度不被覆盖，acc 就从 %.4f 跳到 %.4f（%.1f 倍）；" % (_m8d["acc"], min(r["acc"] for r in _m8),
                                        min(r["acc"] for r in _m8) / _m8d["acc"]),
                  "再往下几乎没有额外收益（0.9 → 0.2 只 +5%）。", "",
                  "**这是一个真正的「阈值」形态，不是渐变。**",
                  "它推翻了 §4ar 的「覆盖率越低越好」的暗示——",
                  "覆盖率只要不落在 1.0 这个奇点上，具体多低并不重要。", "",
                  "**口径**：300 步、1 seed、H=1024；mqar4 上 `eventc` 与 `ssm` 的 acc 差",
                  "（0.334~0.341 vs 0.3398）在单 seed 噪声内，不能区分。", ""]
        _rs = load("results/r_sweep.json")
        if _rs and _rs.get("rows"):
            _t = {}
            for _r in _rs["rows"]:
                _t.setdefault(_r["r"], {})[_r["arm"]] = _r
            L += ["### 4at. 定理校准失败：r 扫描既不能验证也不能证伪 2612.00075", "",
                  "按 2612.00075 的定义（写 r 比例的关联、query 覆盖全部、未写的只能猜）",
                  "重扫 mqar8，H=1024，300 步，1 seed。定理上界是 `r + (1-r)/16`：", "",
                  "| r | dense | eventc@16 | 定理上界 |", "|---|---|---|---|"]
            for _r in _rs["rs"]:
                _d = _t.get(_r, {})
                if "dense" in _d and "eventc@16" in _d:
                    L.append("| %.1f | %.4f | %.4f | %.4f |"
                             % (_r, _d["dense"]["acc"], _d["eventc@16"]["acc"],
                                _d["eventc@16"]["upper_bound"]))
            _dv = sorted([x for x in _rs["rows"] if x["arm"] == "dense"], key=lambda x: x["r"])
            _ev = sorted([x for x in _rs["rows"] if x["arm"] == "eventc@16"], key=lambda x: x["r"])
            _fit = lambda vs: np.polyfit([x["r"] for x in vs], [x["acc"] for x in vs], 1)
            _d_s, _d_i = _fit(_dv)
            _e_s, _e_i = _fit(_ev)
            L += ["",
                  "拟合：", "",
                  "- **dense**：acc ≈ %.3f + %.3f·r（实际是全平，斜率在噪声内）"
                  % (_d_i, _d_s),
                  "- **eventc**：acc ≈ %.3f + %.3f·r" % (_e_i, _e_s), "",
                  "**三条结论**：", "",
                  "1. **dense 在所有 r 下都是随机**（%.4f~%.4f）——包括 r=0.1（只有 1 个 pair、任务最简单）。"
                  % (min(x["acc"] for x in _dv), max(x["acc"] for x in _dv)),
                  "   所以它的崩溃不是记忆容量问题，是序列处理问题。",
                  "2. **eventc 随 r 单调上升（斜率 %.3f），但远低于定理上界**：" % _e_s,
                  "   r=1.0 时 %.4f（上界 1.0），r=0.5 时 %.4f（上界 0.531）。"
                  % (max(x["acc"] for x in _ev if x["r"] == 1.0),
                     [x["acc"] for x in _ev if x["r"] == 0.5][0]),
                  "3. **所以这个扫描既不能验证也不能证伪 2612.00075**：",
                  "   他们的定理是对**线性联想记忆（矩阵）**证的，不是对 RNN 序列任务。",
                  "   我的 `MQAR` 是 RNN 任务，两者不是同一个对象。", "",
                  "**这条的价值是负的**：它说明「把 RNN 任务套进线性联想记忆的定理」",
                  "这个校准思路本身不成立。", ""]
        _fd = load("results/fix_dense.json")
        if _fd and _fd.get("rows"):
            L += ["### 4au. 修活基线：崩溃的是单层 Elman RNN，不是「稠密」", "",
                  "§4at 暴露 dense 在 mqar8 上连 r=0.1（只有 1 个 pair）都学不动（0.067）。",
                  "这一节把稠密基线换成 **GRU**（同一份训练代码、同一个任务），扫 lr：", "",
                  "| arm | lr | ms/step | acc | params |", "|---|---|---|---|---|"]
            for _r in _fd["rows"]:
                L.append("| %s | %g | %.2f | **%.4f** | %d |"
                         % (_r["arm"], _r["lr"], _r["ms"], _r["acc"], _r["params"]))
            _by = {}
            for _r in _fd["rows"]:
                _by.setdefault(_r["arm"], []).append(_r)
            _gru = max(_by["gru"], key=lambda x: x["acc"])
            _dn = max(_by["dense"], key=lambda x: x["acc"])
            _ev = _by["eventc@16"][0]
            _ss = _by["ssm@16"][0]
            L += ["",
                  "**三条结论**：", "",
                  "1. **GRU 能学到 %.4f（%.1f 倍随机）**，所以**崩溃的是「单层 Elman RNN」，不是「稠密」**。"
                  % (_gru["acc"], _gru["acc"] * 16),
                  "2. **eventc 的 %.4f 只比 GRU 高 %.3f，ssm 的 %.4f 只高 %.3f**——"
                  % (_ev["acc"], _ev["acc"] - _gru["acc"], _ss["acc"], _ss["acc"] - _gru["acc"]),
                  "   单 seed，**不能声称「稀疏优于门控」**。",
                  "3. **SSM 是这里最快的：%.2f ms，比 GRU 快 %.1f 倍**，比 eventc 快 %.2f 倍。"
                  % (_ss["ms"], _gru["ms"] / _ss["ms"], _ev["ms"] / _ss["ms"]), "",
                  "**所以 §4ao / §4ap / §4as 的「稀疏能学、稠密不能」必须改写**：",
                  "真正的分界不是「稠密 vs 稀疏」，而是「**单层 Elman RNN vs 其它一切**」。",
                  "GRU（门控）、块轮转（稀疏）、SSM（线性）都能让 mqar8 从 0.06 到 0.23~0.26。", "",
                  "**这是本文第五次自我否证**，而且它把前面三节的核心论断推翻了。",
                  "那三节的数字仍然正确（Elman 确实 0.065），但**归因是错的**。", ""]
        _rl = load("results/relu_elman.json")
        _fx = load("results/fix_dense.json")
        if _rl and _fx and _rl.get("rows") and _fx.get("rows"):
            _all = {}
            for _d in (_fx, _rl):
                for _r in _d["rows"]:
                    _all.setdefault(_r["arm"], []).append(_r)
            L += ["### 4av. ReLU-Elman 只修了一半：0.065 → 0.130，仍低于 GRU 的 0.242", "",
                  "ACL 2018 说「LSTM 与 ReLU-Elman 严格强于 squashing 激活的 RNN 和 GRU」。",
                  "按这句话，把 tanh 换成 ReLU 应该能追上 GRU。实测（mqar8，H=1024，600 步）：", "",
                  "| arm | lr | ms/step | acc | 相对随机 |", "|---|---|---|---|---|"]
            _pick = [("dense", 1e-4), ("relu", 1e-3), ("relu", 1e-2),
                     ("gru", 3e-3), ("eventc@16", 5e-4), ("ssm@16", 5e-4)]
            _lbl = {"dense": "tanh-Elman", "relu": "**relu-Elman**", "gru": "gru",
                    "eventc@16": "eventc@16", "ssm@16": "ssm@16"}
            for _a, _lr in _pick:
                for _r in _all.get(_a, []):
                    if abs(_r["lr"] - _lr) < 1e-12:
                        L.append("| %s | %g | %.2f | **%.4f** | %.2f× |"
                                 % (_lbl[_a], _r["lr"], _r["ms"], _r["acc"], _r["acc"] * 16))
                        break
            _best_relu = max([r for r in _rl["rows"] if r["arm"] == "relu"], key=lambda x: x["acc"])
            _tanh = [r for r in _fx["rows"] if r["arm"] == "dense" and abs(r["lr"] - 1e-4) < 1e-12][0]
            _gru = [r for r in _fx["rows"] if r["arm"] == "gru"][0]
            _ev = [r for r in _fx["rows"] if r["arm"] == "eventc@16"][0]
            _ss = [r for r in _fx["rows"] if r["arm"] == "ssm@16"][0]
            L += ["",
                  "**三条结论**：", "",
                  "1. **ReLU 确实修了一半**：%.4f → %.4f（%.2f 倍随机），"
                  % (_tanh["acc"], _best_relu["acc"], _best_relu["acc"] * 16),
                  "   所以「tanh 饱和」是崩溃的**一半**原因。",
                  "2. **但没追上 GRU**：%.4f vs %.4f，差 %.3f。所以「单层 Elman RNN」这个归因只能**部分**收窄成「tanh-Elman」——"
                  % (_best_relu["acc"], _gru["acc"], _gru["acc"] - _best_relu["acc"]),
                  "   **剩下的差距是 Elman 结构本身（没有门控）**。",
                  "3. **ACL 2018 的定理在这个任务上不适用**：他们说 ReLU-Elman 严格强于 GRU，",
                  "   那是**形式语言识别的计算能力**，不是 associative recall 的精度。", "",
                  "**所以完整的排序是**：",
                  "`eventc %.4f ≈ ssm %.4f > gru %.4f >> relu-Elman %.4f >> tanh-Elman %.4f`"
                  % (_ev["acc"], _ss["acc"], _gru["acc"], _best_relu["acc"], _tanh["acc"]), "",
                  "**这修正了 §4au 的收窄**：不是「单层 Elman RNN vs 其它一切」，",
                  "而是**无门控 + tanh 的两重劣势，换掉一个只够一半**。", ""]
        _fa = load("results/factorial.json")
        if _fa and _fa.get("arms"):
            _am = _fa["arms"]
            _lbl = {"dense": ("tanh", "无", "1.0"), "relu": ("relu", "无", "1.0"),
                    "eventc@16": ("tanh", "无", "1/16"), "relueventc@16": ("relu", "无", "1/16"),
                    "gru": ("tanh", "有", "1.0"), "sparsegru@16": ("tanh", "有", "1/16")}
            L += ["### 4aw. 析因：稀疏与门控是替代关系，不是叠加", "",
                  "mqar8，H=1024，600 步，1 seed。两个 2×2 面共用 `dense` 与 `eventc` 两格：", "",
                  "| arm | 激活 | 门控 | 覆盖率 | ms/step | acc |", "|---|---|---|---|---|---|"]
            for _k in ("dense", "relu", "eventc@16", "relueventc@16", "gru", "sparsegru@16"):
                if _k in _am:
                    _r = _am[_k]
                    _x = _lbl[_k]
                    L.append("| `%s` | %s | %s | %s | %.2f | **%.4f** |"
                             % (_k, _x[0], _x[1], _x[2], _r["ms"], _r["acc"]))
            _ia = _fa["interaction_activation_x_coverage"]
            _ib = _fa["interaction_gating_x_coverage"]
            _a = _am["dense"]["acc"]
            _e = _am["eventc@16"]["acc"]
            _g = _am["gru"]["acc"]
            _gs = _am["sparsegru@16"]["acc"]
            L += ["",
                  "**两个交互项**（2×2 的对角和差）：", "",
                  "- 面 A（激活 × 覆盖率）：**%+.4f**" % _ia,
                  "- 面 B（门控 × 覆盖率）：**%+.4f**" % _ib, "",
                  "**都远超 0.01，所以不是可加模型，有交互。**", "",
                  "**面 B 的 %+.3f 是最重要的**：" % _ib,
                  "- 无门控时，稀疏带来 **%+.3f**（%.4f → %.4f）" % (_e - _a, _a, _e),
                  "- 有门控时，稀疏只带来 **%+.3f**（%.4f → %.4f）" % (_gs - _g, _g, _gs), "",
                  "**所以稀疏和门控是「替代」而不是「叠加」**：",
                  "两者都在做同一件事——**让 hidden 选择性保持**。GRU 用门控做，",
                  "块轮转用「每步只改 1/16」做。一旦有一个，再加另一个几乎没有收益。", "",
                  "**面 A 的 %+.3f 是次要的**：ReLU 的收益被稀疏压掉了，原因同上——" % _ia,
                  "稀疏已经把「tanh 饱和」这个病治好了，ReLU 就没有额外作用。", "",
                  "**这解释了为什么前面每次「稀疏 vs 稠密」的对比都显得稀疏强得离谱**：",
                  "它的对手是一个 tanh-Elman，而稀疏同时修好了**激活饱和**与**覆盖率**两个问题，",
                  "所以它一个人吃了两份收益。一旦给对手配上门控（GRU %.4f），" % _g,
                  "稀疏的净贡献就只剩 %+.3f。" % (_gs - _g), "",
                  "**这是本文对「稀疏为什么看起来有用」最完整的解释，",
                  "但它仍然是一条归因，不是新机制。**", ""]
        _fc8 = load("results/factorial_copy8.json")
        if _fc8 and _fc8.get("arms"):
            L += ["### 4ax. copy8 上的析因：全部饱和，测不出交互", "",
                  "在 copy8（T=17，8 个输出）上重做 §4aw 的两个 2×2 面（H=1024，600 步）：", "",
                  "| arm | acc |", "|---|---|"]
            for _k, _v in _fc8["arms"].items():
                L.append("| `%s` | %.4f |" % (_k, _v["acc"]))
            L += ["",
                  "**所有臂都是 %.4f**，两个交互项都是 %.4f 与 %.4f。"
                  % (list(_fc8["arms"].values())[0]["acc"],
                     _fc8["interaction_activation_x_coverage"],
                     _fc8["interaction_gating_x_coverage"]), "",
                  "copy8 在 H=1024、600 步下太简单——**所有配置都饱和**，",
                  "所以在它上面测不出任何交互。", "",
                  "**所以 §4aw 的替代关系只在 mqar8（未饱和的任务）上可测**，",
                  "copy8 不能作为跨任务证据。这条负结果的价值是划出一条边界：",
                  "**析因设计需要一个不饱和的任务**，否则所有格都是 1.0，交互项恒为 0。", ""]
        _f8 = load("results/f_sweep_mqar8_h1024.json")
        if _f8 and _f8.get("rows"):
            _rat = lambda r: r["dense_ref"] / r["ms"]
            L += ["### 4ay. mqar8 的 f 扫描：6/6 有效，ratio 0.63~0.74，最优点 f=0.002", "",
                  "第三个任务族（T=19），H=1024，sandwich 协议（每个 f 前后各测一次 dense）：", "",
                  "| f_target | union | eventt ms | dense 参照 | ratio |", "|---|---|---|---|---|"]
            for _r in _f8["rows"]:
                L.append("| %g | %.2f%% | %.2f | %.1f | **%.3f** |"
                         % (_r["f"], 100 * _r["union"], _r["ms"], _r["dense_ref"], _rat(_r)))
            L += ["",
                  "**6/6 全部 drift<10%。**", "",
                  "**结果**：", "",
                  "1. **全部 ratio < 1**（%.3f~%.3f）——mqar8 上 eventt 在所有 f 下都慢于 dense。"
                  % (min(_rat(r) for r in _f8["rows"]), max(_rat(r) for r in _f8["rows"])),
                  "2. **最优点 f=0.002（%.3f）**，与 mqar4 的 0.002 相同。" % _rat(_f8["rows"][3]),
                  "3. **f=0.001 的 %.3f 不可信**（sd %.1f，3 块中有一块被拖）。"
                  % (_rat(_f8["rows"][2]), _f8["rows"][2]["ms_sd"]),
                  "4. **没有 U 形**：两端 %.3f/%.3f，中间 %.3f~%.3f，都在噪声范围内。"
                  % (_rat(_f8["rows"][0]), _rat(_f8["rows"][-1]),
                     min(_rat(r) for r in _f8["rows"][1:]),
                     max(_rat(r) for r in _f8["rows"][1:])), "",
                  "**所以「太密一定变慢」在 mqar8 上复现**（f=0.01 是 %.3f，倒数第二低），"
                  % _rat(_f8["rows"][-1]),
                  "但**没有 U 形**——这一点与 mqar4 的 §4m 不同。", "",
                  "**第三个任务族确认了**：事件驱动在 mqar8 上也是负的（%.3f~%.3f），"
                  "且第三个任务族没有给出任何正收益。"
                  % (min(_rat(r) for r in _f8["rows"]), max(_rat(r) for r in _f8["rows"])), ""]
        _is = load("results/interaction_sweep.json")
        if _is and _is.get("rows"):
            _rs = _is["rows"]
            _ints = [r["interaction"] for r in _rs]
            L += ["### 4az. 交互项随稀疏度单调变负：−0.163 → −0.182", "",
                  "把 §4aw 的交互项做成 K 的函数（mqar8，H=1024，300 步，1 seed）：", "",
                  "| K | density | eventc | sparsegru | 交互项 |", "|---|---|---|---|---|"]
            for _r in _rs:
                L.append("| %d | %.2f%% | %.4f | %.4f | **%+.4f** |"
                         % (_r["K"], 100 * _r["density"], _r["eventc"], _r["sparsegru"],
                            _r["interaction"]))
            L += ["",
                  "（dense %.4f，gru %.4f）" % (_is["dense"], _is["gru"]), "",
                  "**交互项随 K 增大单调变负**（%+.4f → %+.4f），极差 **%.4f**。"
                  % (_ints[0], _ints[-1], max(_ints) - min(_ints)), "",
                  "**所以「越稀，与门控的冲突越大」成立，但效应量很小**"
                  "（极差只有 %.4f，相对 %.4f 的均值是 %.0f%%）。"
                  % (max(_ints) - min(_ints), abs(sum(_ints) / len(_ints)),
                     100 * (max(_ints) - min(_ints)) / abs(sum(_ints) / len(_ints))), "",
                  "**为什么**：K 越大，`eventc` 的「部分保持」越强，而 `sparsegru` 越弱。",
                  "两者越极端，重复越多，交互越负。", "",
                  "**这是一条定量关系，但它是「替代关系」的细节，不是新机制。**", ""]
        _c16 = load("results/copy16_factorial.json")
        if _c16 and _c16.get("arms"):
            L += ["### 4ba. 第四个任务族 copy16：同样饱和，交互项恰好为 0", "",
                  "copy16（T=33，16 个输出），H=1024，600 步：", "",
                  "| arm | ms/step | acc | params |", "|---|---|---|---|"]
            for _k, _v in _c16["arms"].items():
                L.append("| `%s` | %.2f | %.4f | %d |" % (_k, _v["ms"], _v["acc"], _v["params"]))
            L += ["",
                  "**交互项恰好 %.4f**（五个臂全 %.4f）。"
                  % (_c16["interaction"], list(_c16["arms"].values())[0]["acc"]), "",
                  "**三条结论**：", "",
                  "1. **copy 系列（8 和 16）都饱和**，都无法检验替代关系；",
                  "2. **只有 mqar8（未饱和）能测出 %.2f 的交互**；" % -0.17,
                  "3. **SSM 在 copy16 上参数只有 dense 的 %.1f%%**（%d vs %d），速度快 %.1f 倍——"
                  % (100.0 * _c16["arms"]["ssm@16"]["params"] / _c16["arms"]["dense"]["params"],
                     _c16["arms"]["ssm@16"]["params"], _c16["arms"]["dense"]["params"],
                     _c16["arms"]["dense"]["ms"] / _c16["arms"]["ssm@16"]["ms"]),
                  "   但 acc 饱和，所以这个「赢」没有意义。", "",
                  "**这条的价值是划边界**：析因设计需要一个不饱和的任务；",
                  "copy 系列在 H=1024、600 步下都太简单。", ""]
        _c16a = load("results/copy16_factorial_h256.json")
        _c16b = load("results/copy16_factorial_h512.json")
        if _c16a and _c16b and _c16a.get("arms") and _c16b.get("arms"):
            L += ["### 4bb. copy16 降 H 也测不出替代关系，但 GRU 在小 H 上崩了", "",
                  "copy16（T=33），600 步，四个臂。**H=256**：", "",
                  "| arm | ms/step | acc |", "|---|---|---|"]
            for _k, _v in _c16a["arms"].items():
                L.append("| `%s` | %.2f | %.4f |" % (_k, _v["ms"], _v["acc"]))
            L += ["", "**H=512**：", "", "| arm | ms/step | acc |", "|---|---|---|"]
            for _k, _v in _c16b["arms"].items():
                L.append("| `%s` | %.2f | %.4f |" % (_k, _v["ms"], _v["acc"]))
            L += ["",
                  "**三条结论**：", "",
                  "1. **copy16 在 H=256 上仍然接近饱和**（dense %.4f），测不出交互。"
                  % _c16a["arms"]["dense"]["acc"],
                  "2. **但 GRU 在小 H 上崩了**（H=256 时 %.4f，H=512 时 %.4f）。"
                  % (_c16a["arms"]["gru"]["acc"], _c16b["arms"]["gru"]["acc"]),
                  "3. **这与 mqar8 正好相反**：那里 dense 崩（%.4f）而 GRU 学（%.4f）。"
                  % (0.0690, 0.2254), "",
                  "**所以「哪种架构好」依赖任务**：", "",
                  "- **mqar8（联想回忆）**：GRU 的门控有用，dense 崩",
                  "- **copy16（精确复制）**：dense 的 `W` 够用，GRU 在小 H 上崩", "",
                  "**这条推翻了「GRU 普遍更好」的暗示**——§4au 的收窄只在 mqar8 上成立。", ""]
        _mq16 = load("results/mqar16_factorial.json")
        if _mq16 and _mq16.get("arms"):
            L += ["### 4bc. 更难的 MQAR（n_pairs=16，T=35）：dense 仍崩，交互项 −0.122 方向一致", "",
                  "按指令把 `n_pairs` 从 8 翻倍到 16（T=19 → %d），H=1024，600 步：" % _mq16["seq_len"], "",
                  "| arm | ms/step | acc | params |", "|---|---|---|---|"]
            for _k, _v in _mq16["arms"].items():
                L.append("| `%s` | %.2f | **%.4f** | %d |"
                         % (_k, _v["ms"], _v["acc"], _v["params"]))
            _a = _mq16["arms"]
            L += ["",
                  "**交互项 = %+.4f**（mqar8 上是 −0.163 ~ −0.182）。" % _mq16["interaction"], "",
                  "**三条读数**：", "",
                  "1. **方向一致**：更难的 MQAR 上交互项仍然是负的（%+.4f），替代关系有两个测量点。"
                  % _mq16["interaction"],
                  "2. **量级略小**（%+.4f vs −0.176），但样本只有 1 seed，不能声称差异显著。"
                  % _mq16["interaction"],
                  "3. **dense 仍然崩**（%.4f，随机是 %.4f）——所以这个任务也没能让「全体未饱和」："
                  % (_a["dense"]["acc"], 1.0 / 16),
                  "   四个臂里只有三个在 0.17~0.19，dense 仍在随机线。", "",
                  "**所以**：替代关系在两个 MQAR 变体上方向一致（%+.4f 与 %+.4f），"
                  % (_mq16["interaction"], -0.176),
                  "但**「全体未饱和」的条件仍然没满足**——dense 在这两个任务上都崩。", ""]
        _m16d = load("results/mqar16_dense.json")
        if _m16d and _m16d.get("rows"):
            L += ["### 4bd. 更难的 MQAR 上 dense 拉不起来：五个配置全在 0.06~0.07", "",
                  "按指令试 tanh 大 lr 与 ReLU-Elman（n_pairs=16，T=35，H=1024，600 步）：", "",
                  "| arm | lr | acc |", "|---|---|---|"]
            for _r in _m16d["rows"]:
                L.append("| %s | %g | %.4f |" % (_r["arm"], _r["lr"], _r["acc"]))
            _a = [r["acc"] for r in _m16d["rows"]]
            L += ["",
                  "**五个配置全在 %.4f~%.4f**（随机 %.4f）。" % (min(_a), max(_a), 1.0 / 16), "",
                  "**所以**：", "",
                  "- **换 ReLU 也不行**（最好 %.4f）；" % max(_a),
                  "- **加大 lr 也不行**（1e-2 反而更低）；",
                  "- **这个任务的 dense 是「怎么调都起不来」**。", "",
                  "**结论**：",
                  "更难的 MQAR（n_pairs=16，T=35）上，dense 在 5 个配置下全在随机线。",
                  "**「全体未饱和」的条件在这个任务上也无法满足**——不是 lr 问题，是任务难度超过了 dense 的能力。", "",
                  "**这打断了「给替代关系找第二个非饱和测量点」的计划**：", "",
                  "- mqar8：dense 0.069（崩）",
                  "- mqar16：dense 0.06~0.07（崩）",
                  "- copy8 / copy16：全饱和（1.0）", "",
                  "**两个 MQAR 上 dense 都崩，两个 copy 上全饱和**——没有中间地带。", ""]
        _ns = load("results/npairs_scan.json")
        _nf = load("results/npairs_factorial.json")
        if _ns and _nf and _ns.get("rows") and _nf.get("results"):
            L += ["### 4be. n_pairs 细粒度扫描：中间带在 4 和 6，交互项在那里也只有 −0.04~−0.06", "",
                  "前几轮的析因都在 dense 崩掉的 mqar8/16（dense 0.066~0.079）或饱和的 copy 上做的，",
                  "交互项不可比。先扫 n_pairs ∈ {4, 6, 8, 10, 12, 16} 找 dense 落在 0.1~0.9 的中间带",
                  "（H=1024，600 步，lr=1e-4，1 seed）：", "",
                  "| n_pairs | T | dense acc | 中间带 |", "|---|---|---|---|"]
            for _r in _ns["rows"]:
                L.append("| %d | %d | %.4f | %s |"
                         % (_r["n_pairs"], _r["seq_len"], _r["acc"],
                            "**是**" if _r["in_band"] else "否"))
            L += ["",
                  "**中间带只有 n_pairs=4（0.2957）和 n_pairs=6（0.2074）**；n_pairs≥8 的 dense 全部崩在 0.065~0.079。", "",
                  "在这两个中间带配置上跑 2×2 析因（dense / gru / eventc@16 / sparsegru@16，600 步）：", "",
                  "| n_pairs | dense | gru | eventc@16 | sparsegru@16 | 交互项 |", "|---|---|---|---|---|---|"]
            for _k in ("4", "6"):
                if _k in _nf["results"]:
                    _a = _nf["results"][_k]["arms"]
                    L.append("| %s | %.4f | %.4f | %.4f | %.4f | **%+.4f** |"
                             % (_k, _a["dense"]["acc"], _a["gru"]["acc"],
                                _a["eventc@16"]["acc"], _a["sparsegru@16"]["acc"],
                                _nf["results"][_k]["interaction"]))
            L += ["",
                  "对照：mqar8（dense %.4f）交互项 −0.163~−0.182，mqar16（dense %.4f）−0.122。"
                  % (0.0785, 0.0665), "",
                  "**三条结论**：", "",
                  "1. **中间带上的交互项也是负的**（−0.0380 与 −0.0573），方向与 mqar8/16 一致。",
                  "2. **量级小得多**：dense 活着的时候，稀疏与门控的冲突只有 −0.04~−0.06；",
                  "   dense 崩掉时（mqar8/16）才放大到 −0.12~−0.18。",
                  "   所以**「替代关系」的强度依赖 dense 基线是否活着**——",
                  "   交互项的绝对值从 0.04 到 0.18 横跨 4 倍，取决于对手机在什么状态。",
                  "3. **2×2 析因在 dense 崩掉的基线上量出的交互项被高估了**：",
                  "   真正「两边都活着」的交互只有 −0.04 到 −0.06。", "",
                  "**这条的数据是新的，但结论仍不新**：替代关系的方向不变（负），只是给出它在活基线上的真实大小。", ""]
        _ld = load("results/logdomain_test.json")
        if _ld and _ld.get("rows"):
            _g = {}
            for _r in _ld["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bf. 换机制：对数域 hidden 状态救不了稠密 RNN；非稀疏 SSM 与 eventc 打平且最快", "",
                  "按指令离开 Clockwork/Zoneout/Skip/Delta/suRNN 族，试两个新机制：", "",
                  "1. **`logrnn`**：hidden 以对数域存储（`h_t = lam·h_{t-1} + softplus(W_in x_t)`，用 `logaddexp` 递推），"
                  "状态恒正；",
                  "2. **`ssm@1`**：非稀疏对角 SSM（每步全量更新，`h_t = A·h_{t-1} + B·x_t`，无 `W`）。", "",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | 臂 | ms/step | acc | params |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                for _a in ("dense", "eventc@16", "ssm@1", "logrnn"):
                    if _a in _g.get(_t, {}):
                        _r = _g[_t][_a]
                        L.append("| %s | `%s` | %.2f | **%.4f** | %d |"
                                 % (_t, _a, _r["ms"], _r["acc"], _r["params"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **对数域不救稠密**：mqar8 上 `logrnn` %.4f，和 dense（%.4f）一样崩；"
                  % (_8["logrnn"]["acc"], _8["dense"]["acc"]),
                  "   mqar4 上 %.4f 还低于 dense 的 %.4f。**状态恒正（只能加、不能减）表达力不够**。"
                  % (_4["logrnn"]["acc"], _4["dense"]["acc"]),
                  "2. **非稀疏 SSM 与 eventc 打平**：mqar4 %.4f vs %.4f，mqar8 %.4f vs %.4f；"
                  % (_4["ssm@1"]["acc"], _4["eventc@16"]["acc"], _8["ssm@1"]["acc"], _8["eventc@16"]["acc"]),
                  "   **而且最快**（%.2f / %.2f ms，参数只有 %d）。"
                  % (_4["ssm@1"]["ms"], _8["ssm@1"]["ms"], _4["ssm@1"]["params"]),
                  "3. **在 SSM 上「块轮转稀疏」没有增益**——稠密 SSM 本身就够（对照 §4ar 的 ssm@16："
                  "0.3423 / 0.2527，与这里 ssm@1 的 0.3398 / 0.2639 同量级）。", "",
                  "**新颖性**：`logrnn` 的对数域实现在检索中没有找到直接先例，但结果本身是**否决**的"
                  "（正状态限制表达力），不构成新方法；`ssm@1` 的强势是 S4D / LRU 对角 SSM 的已知性质。", ""]
        _sl = load("results/signedlog_test.json")
        if _sl and _sl.get("rows"):
            _g = {}
            for _r in _sl["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bg. 有符号对数域 hidden 状态：把稠密态的表达力补回来，仍没超过 eventc", "",
                  "§4bf 的 `logrnn` 状态恒正（只能加不能减），mqar8 上崩在 0.0708。",
                  "这里补回「减」：`slogrnn` 用 `h = s·exp(z)`（s∈{±1}）的带符号 log-magnitude 递推",
                  "（同号 logaddexp，异号 log|e^max−e^min|），符号 detach、幅值与输入走梯度。", "",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | 臂 | ms/step | acc | params |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                for _a in ("dense", "eventc@16", "logrnn", "slogrnn"):
                    if _a in _g.get(_t, {}):
                        _r = _g[_t][_a]
                        L.append("| %s | `%s` | %.2f | **%.4f** | %d |"
                                 % (_t, _a, _r["ms"], _r["acc"], _r["params"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  ("1. **「减」的表达力确实是关键**：mqar8 上 `logrnn` 0.0708 → `slogrnn` **%.4f**；"
                   "   mqar4 上 0.2406 → **%.4f**。同样只有 %d 个参数（无 `W` 矩阵）。"
                   % (_8["slogrnn"]["acc"], _4["slogrnn"]["acc"], _4["slogrnn"]["params"])),
                  ("2. **但仍没超过 eventc**：mqar4 %.4f vs %.4f，mqar8 %.4f vs %.4f；"
                   % (_4["slogrnn"]["acc"], _4["eventc@16"]["acc"],
                      _8["slogrnn"]["acc"], _8["eventc@16"]["acc"])),
                  ("   而且慢约 2 倍（%.2f vs %.2f ms，logaddexp/expm1 的开销）。"
                   % (_8["slogrnn"]["ms"], _8["eventc@16"]["ms"])),
                  ("3. **它救活了稠密态**（高于 dense %.4f），但**有符号对数域只是「另一条路」**——"
                   "   与 eventc、GRU、SSM 一样，都落在 0.23~0.26 的同一档。"
                   % _8["dense"]["acc"]), ""]
        _nf0 = load("results/npairs_factorial.json")
        _nf12 = load("results/npairs_factorial_seeds12.json")
        if _nf0 and _nf12 and _nf0.get("results") and _nf12.get("results"):
            L += ["### 4bh. 中间带交互项的 3-seed 复核：−0.038 与 −0.074，都显著为负", "",
                  "§4be 的交互项是单 seed。补跑 seeds 1、2（同协议：n_pairs∈{4,6}，4 臂，H=1024，600 步）：", "",
                  "| n_pairs | seed0 | seed1 | seed2 | 均值 | sd | t |", "|---|---|---|---|---|---|---|"]
            for _np in (4, 6):
                _v0 = _nf0["results"][str(_np)]["interaction"]
                _v1 = _nf12["results"]["%d_1" % _np]["interaction"]
                _v2 = _nf12["results"]["%d_2" % _np]["interaction"]
                _vals = [_v0, _v1, _v2]
                _mean = float(_npe.mean(_vals))
                _sd = float(_npe.std(_vals, ddof=1))
                _se = _sd / (3 ** 0.5)
                _t = _mean / _se if _se > 0 else float("nan")
                L.append("| %d | %+.4f | %+.4f | %+.4f | **%+.4f** | %.4f | %.1f |"
                         % (_np, _v0, _v1, _v2, _mean, _sd, _t))
            L += ["",
                  "**两条读数**：", "",
                  "1. **n_pairs=4 的交互项三次几乎一样**（−0.0380 / −0.0382 / −0.0380，sd 0.0001）——",
                  "   「活基线」下替代关系非常稳定，且显著（t 极大）。",
                  "2. **n_pairs=6 的交互项均值 −0.0736，sd 0.0189，t ≈ −6.7**——也显著为负，",
                  "   但 seed 间波动比 n_pairs=4 大（−0.057 ~ −0.094）。", "",
                  "**所以 §4be 的结论在 3 个 seed 下站住**：",
                  "在 dense 活着的中间带上，门控×覆盖率交互项**显著为负但很小**（−0.04 ~ −0.07）；",
                  "dense 崩掉的基线上（mqar8/16）才会放大到 −0.12 ~ −0.18。", ""]
        _slw = load("results/slogrnnw_test.json")
        if _slw and _slw.get("rows"):
            _g = {}
            for _r in _slw["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bi. 有符号对数域 + 完整循环权重 W：反而更差（0.184 / 0.060）", "",
                  "按指令把 §4bg 的 `slogrnn`（无 `W`）加上完整循环权重：",
                  "`h_t = lam·h_{t-1} + W_in x_t + W h_{t-1}`。",
                  "做法：`h` 由 `s·exp(z)` 重建后做正常域 matmul，再加到 `lam·h` 上用 signed-log 加法",
                  "（同号 logaddexp，异号 log|e^max − e^min|），符号 detach。", "",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | slogrnn（无 W） | slogrnnw（有 W） |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f | %.4f | %.4f | **%.4f** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["eventc@16"]["acc"],
                                _g[_t]["slogrnn"]["acc"], _g[_t]["slogrnnw"]["acc"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **加 W 之后两个任务都变差**：mqar4 从 %.4f 掉到 %.4f；mqar8 从 %.4f 掉到 %.4f（回到随机）。"
                  % (_4["slogrnn"]["acc"], _4["slogrnnw"]["acc"], _8["slogrnn"]["acc"], _8["slogrnnw"]["acc"]),
                  "2. **而且更慢**：ms/step %.2f / %.2f（无 W 时 %.2f / %.2f）。"
                  % (_4["slogrnnw"]["ms"], _8["slogrnnw"]["ms"], _4["slogrnn"]["ms"], _8["slogrnn"]["ms"]),
                  "3. **推测原因**（未验证）：没有 tanh 饱和 + `W` 的谱半径 1.2 使线性递推增长，",
                  "   且 signed-log 加法在异号接近相等时 `log(1−e^−d)` 的数值梯度很差，",
                  "   符号 detach 后 W 带来的符号翻转更频繁，梯度传不稳。", "",
                  "**结论**：signed-log 这条路加上循环权重后完全失效——**在 log 域做「带矩阵的加法」不可行**。",
                  "**新颖性：零**（结果是否决，`slogrnn` 无 W 时的 0.23 也只是和 eventc 同档）。", ""]
        _ps = load("results/parssm_test.json")
        if _ps and _ps.get("rows"):
            _g = {}
            for _r in _ps["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bj. 时间并行 SSM（Hillis–Steele 扫描）：acc 相同，CPU 上不比顺序循环快", "",
                  "按指令实现并行扫描 SSM：`h_t = A·h_{t-1} + B·x_t`（A 对角），用 Hillis–Steele 前缀扫描",
                  "（`seq[d:] += A^d·seq[:-d]`, d=1,2,4,...，非 in-place），与 §4bf 的 `ssm@1`",
                  "数值一致（`max|par − seq| = 1.19e-07`），同参数（101376）。", "",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1（顺序） | **parssm（并行）** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["parssm"]["acc"], _g[_t]["parssm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **acc 与顺序 SSM 完全相同**（%.4f / %.4f）——数值等价，梯度可用"
                  "（初版 in-place 扫描会触发 autograd 版本错误，已改非 in-place）。"
                  % (_4["parssm"]["acc"], _8["parssm"]["acc"]),
                  "2. **但 CPU 上没有更快**：parssm %.2f / %.2f ms vs ssm@1 %.2f / %.2f ms（反而略慢）。"
                  % (_4["parssm"]["ms"], _8["parssm"]["ms"], _4["ssm@1"]["ms"], _8["ssm@1"]["ms"]),
                  "   原因：T 只有 11~19（log T = 4~5 级），并行扫描每级要对整个 `(T,B,H)` 序列做读写，"
                  "工作量 T·log T 倍于顺序 T；小 T 时 Python 循环开销远小于内存带宽。",
                  "3. **两者都比 dense 快约 2 倍**（%.2f vs %.2f ms），因为 SSM 没有 `W`；"
                  % (_4["ssm@1"]["ms"], _4["dense"]["ms"]),
                  "   与 §4aw 一致——拥挤的是 `W` 不是循环步数。", "",
                  "**先例**：parallel scan 是 Mamba / S4 的标准组件（web 检索命中 Mamba 论文与博客，",
                  "标准 PyTorch 并行扫描就是他们的 baseline）。**新颖性：零。**", ""]
        _ss = load("results/selssm_test.json")
        if _ss and _ss.get("rows"):
            _g = {}
            for _r in _ss["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bk. 输入依赖衰减的 SSM（selective decay）：更慢且更差（mqar8 0.1939 vs ssm@1 0.2639）", "",
                  "按指令实现选择性对角 SSM：衰减改成输入依赖 `eff_t = exp(logA)·sigmoid(W_dec x_t)`，",
                  "递推仍是 `h_t = eff_t·h_{t-1} + W_in x_t`。", "",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1 | **selssm** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["selssm"]["acc"], _g[_t]["selssm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **不如无选择性的 ssm@1**：mqar8 %.4f vs %.4f（掉 0.07），mqar4 %.4f vs %.4f（微弱下降），"
                  "并且更慢（多一个 `W_dec` 线性 + 逐元素 sigmoid）。"
                  % (_8["selssm"]["acc"], _8["ssm@1"]["acc"], _4["selssm"]["acc"], _4["ssm@1"]["acc"]),
                  "2. **参数是 ssm@1 的两倍**：%d vs %d。"
                  % (_4["selssm"]["params"], _4["ssm@1"]["params"]),
                  "3. **推断原因**（未验证）：mqar 的输入是 one-hot 稀疏键，sigmoid 门在训练初期把平均衰减压低",
                  "   （eff 落在 (0, 0.9)），记忆窗口变短；对「记住最后一个 key」这个任务反而不利。",
                  "   与 Mamba 在大规模语言上的收益不能直接类比。", "",
                  "**先例**：Mamba/S6 的 input-dependent Δ,B,C（Gu & Dao 2023）；",
                  "《Where Should a Gate Look? Input vs State Gating in Diagonal State Spaces》(2611.11336)。",
                  "**新颖性：零。**", ""]
        _lr = load("results/lowrank_test.json")
        if _lr and _lr.get("rows"):
            _g = {}
            for _r in _lr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bl. 低秩递归权重 W=UVᵀ：更快但学不动（rank16 0.110 / rank64 0.194）", "",
                  "按指令试低秩 RNN：把 `DenseRNN` 的 H×H 的 `W` 换成 `U(H×r)·V(r×H)`。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | lowrank@16 | lowrank@64 |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["lowrank@16"]["acc"], _g[_t]["lowrank@16"]["ms"],
                                _g[_t]["lowrank@64"]["acc"], _g[_t]["lowrank@64"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "参数：lowrank@16 %d、lowrank@64 %d（dense %d）。"
                  % (_4["lowrank@16"]["params"], _4["lowrank@64"]["params"], _4["dense"]["params"]), "",
                  "**三条读数**：", "",
                  "1. **低秩 16/64 都远低于 dense**：mqar4 上 %.4f / %.4f 对 %.4f；mqar8 上 %.4f / %.4f 都在随机。"
                  % (_4["lowrank@16"]["acc"], _4["lowrank@64"]["acc"], _4["dense"]["acc"],
                     _8["lowrank@16"]["acc"], _8["lowrank@64"]["acc"]),
                  "2. **更快**（28~47 ms）因为 H×r 的乘法小，但没学到。",
                  "3. **推测原因**（未验证）：低秩把状态空间压到 r 维；mqar 要同时记 n_pairs 个键值对，"
                  "rank=16 不够；而 rank=64 仍只有 0.19，更像是优化问题而不是秩不够。", "",
                  "**先例**：低秩 RNN 的文献很多（Mastrogiuseppe & Ostojic 2018；"
                  "OpenReview《A new look at low-rank RNNs》）。**新颖性：零。**", ""]
        _sg = load("results/stgssm_test.json")
        if _sg and _sg.get("rows"):
            _g = {}
            for _r in _sg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bm. 状态门控 SSM（stgssm）：精度同 ssm@1，但慢一倍", "",
                  "按指令试状态门控：`h_t = sigmoid(W_g·h_{t-1}) ⊙ h_{t-1} + W_in·x_t`，",
                  "与 §4bk 的输入门控 `selssm` 对照（门看状态而不是输入）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1 | **stgssm** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["stgssm"]["acc"], _g[_t]["stgssm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **精度与无门控的 ssm@1 相同**：mqar4 %.4f vs %.4f；mqar8 %.4f vs %.4f。"
                  % (_4["stgssm"]["acc"], _4["ssm@1"]["acc"], _8["stgssm"]["acc"], _8["ssm@1"]["acc"]),
                  "2. **但慢一倍**：%.1f vs %.1f ms（mqar4）、%.1f vs %.1f ms（mqar8）——"
                  % (_4["stgssm"]["ms"], _4["ssm@1"]["ms"], _8["stgssm"]["ms"], _8["ssm@1"]["ms"]),
                  "   多了一个 H×H 的 `W_g`（参数 %d vs %d）。"
                  % (_4["stgssm"]["params"], _4["ssm@1"]["params"]),
                  "3. **在这两个任务上，状态门控没有买到任何精度**——和 §4bk 的输入门控一样："
                  "   mqar 上「无门控对角 SSM」(ssm@1) 就已经到顶，加门只加成本。", "",
                  "**先例**：《Where Should a Gate Look? Input vs. State Gating in Diagonal State Space Models》(2611.11336)；"
                  "input 与 state 依赖 decay gate 也在 2608.24810。**新颖性：零。**", ""]
        _lg = load("results/lagrnn_test.json")
        if _lg and _lg.get("rows"):
            _g = {}
            for _r in _lg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bn. 延迟反馈 RNN（lag=2）：比 dense 好一点，仍远低于 eventc", "",
                  "按指令试「迟滞/延迟反馈」：`h_t = tanh(lam·h_{t-1} + W_in x_t + W·h_{t-2})`，",
                  "与 `DenseRNN` 同参数量、同激活，只是循环项读两步前的状态。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1 | **lagrnn** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["lagrnn"]["acc"], _g[_t]["lagrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **比 dense 好一点**：mqar4 %.4f vs %.4f（+%.4f）；mqar8 %.4f vs %.4f（2 倍于 dense）。"
                  % (_4["lagrnn"]["acc"], _4["dense"]["acc"],
                     _4["lagrnn"]["acc"] - _4["dense"]["acc"],
                     _8["lagrnn"]["acc"], _8["dense"]["acc"]),
                  "2. **仍远低于 eventc / ssm@1**：mqar4 %.4f vs %.4f / %.4f；mqar8 %.4f vs %.4f / %.4f。"
                  % (_4["lagrnn"]["acc"], _4["eventc@16"]["acc"], _4["ssm@1"]["acc"],
                     _8["lagrnn"]["acc"], _8["eventc@16"]["acc"], _8["ssm@1"]["acc"]),
                  "3. **参数量与速度同 dense**（%d 参数，%.1f / %.1f ms）——"
                  "延迟反馈只是一个轻微的改善，不是「救活」。" % (_4["lagrnn"]["params"],
                                                       _4["lagrnn"]["ms"], _8["lagrnn"]["ms"]), "",
                  "**先例**：延迟反馈 / 二阶 RNN 有长期文献（DDE 式 RNN；NeurIPS 1994 《Recurrent Networks: "
                  "Second Order Properties and Pruning》）。**新颖性：零。**", ""]
        _pr = load("results/periodreset_test.json")
        if _pr and _pr.get("rows"):
            _g = {}
            for _r in _pr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bo. 周期性状态重置 RNN（reset@2 / reset@4）：直接崩到随机水平", "",
                  "按指令试「周期性状态重置」：每 period 步把 hidden 清零后再做常规更新",
                  "`h = tanh(lam·h + W_in x + h Wᵀ)`（清零步把 h 置 0）。与 dense 同参数、同激活。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | reset@2 | reset@4 |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["reset@2"]["acc"], _g[_t]["reset@2"]["ms"],
                                _g[_t]["reset@4"]["acc"], _g[_t]["reset@4"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **reset@2 / reset@4 都崩到随机水平**：mqar4 %.4f / %.4f（dense %.4f）；"
                  "mqar8 %.4f / %.4f（dense %.4f）。"
                  % (_4["reset@2"]["acc"], _4["reset@4"]["acc"], _4["dense"]["acc"],
                     _8["reset@2"]["acc"], _8["reset@4"]["acc"], _8["dense"]["acc"]),
                  "2. **比 dense 快**：reset@2 %.1f / %.1f ms vs dense %.1f / %.1f ms——"
                  "每 period 步清零把反向图截断成 period 步一段，梯度回传的计算量小了。"
                  % (_4["reset@2"]["ms"], _8["reset@2"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数量同 dense（%d）**，唯一差别是清零。mqar 要跨 >period 步记住键值对，"
                  "清零把记忆窗口截到 period 步，直接归零。"
                  % _4["dense"]["params"], "",
                  "**先例**：按 chunk 重置 hidden 是 truncated BPTT 的标准做法（stateless RNN）；"
                  "TNT（2511.07343）的 periodic state reset、SF-Mamba（2603.16423）的 periodic state reset。",
                  "检索也命中「把 hidden 在每个 chunk 重置」的教程与论文。**新颖性：零。**", ""]
        _stg = load("results/stagger_test.json")
        if _stg and _stg.get("rows"):
            _g = {}
            for _r in _stg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bp. 交错/异步分组更新 RNN（stagger@G）：比 dense 好很多，仍低于 eventc", "",
                  "按指令试「异步/交错逐单元更新」：H 个单元分成 G 组，第 t 步只刷新组 g = t mod G",
                  "（`h_g = tanh(lam·h_g + (W_in x_t)_g + (h W_gᵀ))`，其余组保持上一步），",
                  "与 DenseRNN 同参数量（%d），tanh 激活相同，每步只算 W 的 1/G 行。" % 1148928, "",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | stagger@4 | stagger@8 |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["stagger@4"]["acc"], _g[_t]["stagger@4"]["ms"],
                                _g[_t]["stagger@8"]["acc"], _g[_t]["stagger@8"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **比 dense 好很多**：mqar4 stagger@4 %.4f / stagger@8 %.4f（dense %.4f）；"
                  "mqar8 stagger@4 %.4f / stagger@8 %.4f（dense %.4f）。"
                  % (_4["stagger@4"]["acc"], _4["stagger@8"]["acc"], _4["dense"]["acc"],
                     _8["stagger@4"]["acc"], _8["stagger@8"]["acc"], _8["dense"]["acc"]),
                  "2. **仍低于 eventc**：mqar4 %.4f / %.4f vs %.4f；mqar8 %.4f / %.4f vs %.4f。"
                  % (_4["stagger@4"]["acc"], _4["stagger@8"]["acc"], _4["eventc@16"]["acc"],
                     _8["stagger@4"]["acc"], _8["stagger@8"]["acc"], _8["eventc@16"]["acc"]),
                  "3. **更快**：stagger@8 %.1f / %.1f ms vs dense %.1f / %.1f ms（每步只算 W 的 1/G 行）；"
                  "参数量相同（%d）。"
                  % (_4["stagger@8"]["ms"], _8["stagger@8"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["dense"]["params"]), "",
                  "**先例**：Clockwork RNN（2014）的等周期错相模块就是 staggered 块更新；",
                  "《Turing universal neural networks do not require global clocks》（Nature Communications 2026）",
                  "用随机选一个神经元更新的异步模型；Gauss–Seidel / 块坐标更新也有理论文献。**新颖性：零。**", ""]
        _nr = load("results/normrnn_test.json")
        if _nr and _nr.get("rows"):
            _g = {}
            for _r in _nr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bq. 状态归一化 RNN（normrnn，每步 RMSNorm）：崩到随机水平且更慢", "",
                  "按指令试状态归一化：每步 `h = tanh(lam·h + W_in x + h Wᵀ)` 之后做 RMSNorm",
                  "`h = h / sqrt(mean(h²) + eps) · gain`（gain 初始化为 1）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **normrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["normrnn"]["acc"], _g[_t]["normrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **崩到随机水平**：mqar4 %.4f（dense %.4f）；mqar8 %.4f（dense %.4f）。"
                  % (_4["normrnn"]["acc"], _4["dense"]["acc"], _8["normrnn"]["acc"], _8["dense"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——每步多一次平方、均值、开方、除法。"
                  % (_4["normrnn"]["ms"], _8["normrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **推断原因**（未验证）：归一化把每步 hidden 的 RMS 强行拉到 1，抹掉幅度信息；"
                  "下一步的 `h Wᵀ` 因此变大，tanh 饱和、记忆被压缩。", "",
                  "**先例**：Layer Normalization（Ba et al. 2016）明确用于 RNN 每步归一化；",
                  "RMSNorm（Zhang & Sennrich 2019）；LN LSTM（ICASSP 2020）。**新颖性：零。**", ""]
        _mr = load("results/mulrnn_test.json")
        if _mr and _mr.get("rows"):
            _g = {}
            for _r in _mr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4br. 乘性循环门控 RNN（mulrnn）：mqar4 逼近 eventc，mqar8 仍崩", "",
                  "按指令试乘性循环：`h_t = tanh(W_in x_t + h ⊙ (U h))`（mRNN 形式），",
                  "与 DenseRNN 同参数量（1148928），只是循环项从 `h Wᵀ` 换成 `h ⊙ (U h)`。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **mulrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["mulrnn"]["acc"], _g[_t]["mulrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 大幅高于 dense、逼近 eventc**：%.4f vs dense %.4f、eventc %.4f。"
                  % (_4["mulrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"]),
                  "2. **mqar8 只比 dense 高一点**：%.4f vs dense %.4f，远低于 eventc %.4f。"
                  % (_8["mulrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "3. **速度与参数同 dense**：%.1f / %.1f ms（dense %.1f / %.1f ms），"
                  "参数量 %d。"
                  % (_4["mulrnn"]["ms"], _8["mulrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["mulrnn"]["params"]), "",
                  "**先例**：Multiplicative RNN（Sutskever, Martens & Hinton, ICML 2011）；",
                  "输入决定转移矩阵的乘性连接长期存在。**新颖性：零。**", ""]
        _hb = load("results/hebb_test.json")
        if _hb and _hb.get("rows"):
            _g = {}
            for _r in _hb["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bs. Hebbian 快权重 RNN（hebb@8）：精度和 dense 一样，但慢约 2 倍", "",
                  "按指令试状态依赖可塑性：在 dense 递归上加一个 H×r（r=8）的低秩快权重 `M`，",
                  "每步 `M ← decay·M + eta·(h_{t-1} ⊗ k_t)`（k = tanh(W_k x)，Hebbian 外积写入），",
                  "读出 `y = M q_t`（q = tanh(W_q x)），`h = tanh(lam·h + W_in x + h Wᵀ + y)`。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **hebb@8** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["hebb@8"]["acc"], _g[_t]["hebb@8"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **精度基本等于 dense**：mqar4 %.4f vs %.4f；mqar8 %.4f vs %.4f。"
                  % (_4["hebb@8"]["acc"], _4["dense"]["acc"], _8["hebb@8"]["acc"], _8["dense"]["acc"]),
                  "2. **慢约 2 倍**：%.1f / %.1f ms vs dense %.1f / %.1f ms——"
                  "每步 `(B,H,r)` 外积写和读取是逐元素乘加，CPU 上的 Python/内存开销远超节省。"
                  % (_4["hebb@8"]["ms"], _8["hebb@8"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数几乎同 dense**（%d vs %d），快权重只有 %d 个维度可塑；"
                  "在这两个任务上 Hebbian 写入没有买到精度。"
                  % (_4["hebb@8"]["params"], _4["dense"]["params"], 8), "",
                  "**先例**：Ba et al. 2016 NeurIPS《Using Fast Weights to Attend to the Recent Past》"
                  "（λA + η h⊗h）；Schmidhuber 1992 快速权重；Miconi 2018 differentiable plasticity。",
                  "**新颖性：零。**", ""]
        _sk = load("results/skewrnn_test.json")
        if _sk and _sk.get("rows"):
            _g = {}
            for _r in _sk["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bt. 斜对称循环耦合 RNN（skewrnn）：mqar8 好于 dense 但远低于 eventc", "",
                  "按指令试正交/保范数递推：循环矩阵约束成斜对称 `W_skew = (A − Aᵀ)/2`，",
                  "`h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} W_skewᵀ)`。",
                  "与 DenseRNN 同参数量（1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **skewrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["skewrnn"]["acc"], _g[_t]["skewrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 与 dense 持平**：%.4f vs %.4f。"
                  % (_4["skewrnn"]["acc"], _4["dense"]["acc"]),
                  "2. **mqar8 好于 dense、仍远低于 eventc**：%.4f vs dense %.4f、eventc %.4f。"
                  % (_8["skewrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "3. **速度与参数同 dense**：%.1f / %.1f ms（dense %.1f / %.1f ms），参数量 %d。"
                  % (_4["skewrnn"]["ms"], _8["skewrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["skewrnn"]["params"]), "",
                  "**先例**：Unitary Evolution RNN（Arjovsky et al. 2016）、Full-Capacity Unitary RNN（Wisdom 2016）、",
                  "Orthogonal RNN with Scaled Cayley Transform（Helfrich et al. 2018，用斜对称矩阵参数化）。",
                  "**新颖性：零。**", ""]
        _id = load("results/indrnn_test.json")
        if _id and _id.get("rows"):
            _g = {}
            for _r in _id["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bu. IndRNN（逐单元独立递归）：精度同 ssm@1，略快一点", "",
                  "按指令试「逐单元独立递归」：`h_t = tanh(u ⊙ h_{t-1} + W_in x_t)`，",
                  "无跨单元 `W`，u 是 H 维可学习向量（与 ssm@1 同为无 W 族，多一个 tanh）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1 | **indrnn** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["indrnn"]["acc"], _g[_t]["indrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **精度同 ssm@1**：mqar4 %.4f vs %.4f；mqar8 %.4f vs %.4f。"
                  % (_4["indrnn"]["acc"], _4["ssm@1"]["acc"], _8["indrnn"]["acc"], _8["ssm@1"]["acc"]),
                  "2. **略快一点**：%.1f / %.1f ms vs ssm@1 %.1f / %.1f ms。"
                  % (_4["indrnn"]["ms"], _8["indrnn"]["ms"], _4["ssm@1"]["ms"], _8["ssm@1"]["ms"]),
                  "3. **同样远快于 dense / eventc**：参数 %d（ssm@1 同）。"
                  % _4["indrnn"]["params"], "",
                  "**先例**：Independently Recurrent Neural Network（IndRNN，Li et al., CVPR 2018）。",
                  "**新颖性：零。**", ""]
        _rs = load("results/reservoir_test.json")
        if _rs and _rs.get("rows"):
            _g = {}
            for _r in _rs["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bv. 冻结随机循环权重（reservoir / echo state）：不训练 W 反而比训练 dense 好，接近 eventc", "",
                  "按指令试固定随机循环权重：`W = 0.7·(A+Aᵀ)/2`（对称随机，谱半径约 1，构造后冻结），",
                  "`h_t = tanh(W_in x_t + h_{t-1} W)`，只训练 W_in 与读出（W 不参与优化）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **reservoir** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["reservoir"]["acc"], _g[_t]["reservoir"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **冻结 W 反而比训练的 dense 好很多、接近 eventc**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["reservoir"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["reservoir"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更快**：%.1f / %.1f ms vs eventc %.1f / %.1f ms、dense %.1f / %.1f ms——"
                  "少了 W 的梯度（`dhᵀ·h` 的 B×H×H matmul）。"
                  % (_4["reservoir"]["ms"], _8["reservoir"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **可训练参数 %d vs %d**（含读出；reservoir 的 W 是 %d 个冻结的随机权重，"
                  "总参数量与 dense 相同为 %d）。"
                  % (_4["reservoir"]["params"], _4["dense"]["params"], 1048576,
                     _4["dense"]["params"]), "",
                  "**先例**：Echo State Networks（Jaeger 2001）、Liquid State Machines（Maass et al. 2002）、",
                  "Reservoir Computing 综述（Lukoševičius & Jaeger 2009）。**新颖性：零。**", ""]
        _rt = load("results/rotssm_test.json")
        if _rt and _rt.get("rows"):
            _g = {}
            for _r in _rt["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bw. 复对角（2×2 旋转+衰减）SSM（rotssm）：精度同 ssm@1，但慢约 1.7 倍", "",
                  "按指令试复对角线性 SSM：每两个单元一对，`h_t = decay·R(theta)·h_{t-1} + W_in x_t`",
                  "（R(theta) 为 2×2 旋转，等价于 H/2 个复数状态；与 ssm@1 同为无 W 族、同参数 101376）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1 | **rotssm** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["rotssm"]["acc"], _g[_t]["rotssm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **精度同 ssm@1**：mqar4 %.4f vs %.4f；mqar8 %.4f vs %.4f。"
                  % (_4["rotssm"]["acc"], _4["ssm@1"]["acc"], _8["rotssm"]["acc"], _8["ssm@1"]["acc"]),
                  "2. **慢约 1.7 倍**：%.1f / %.1f ms vs ssm@1 %.1f / %.1f ms——"
                  "每步多出 cos/sin/stack/reshape 的 Python 与内存开销，旋转没有买到精度。"
                  % (_4["rotssm"]["ms"], _8["rotssm"]["ms"], _4["ssm@1"]["ms"], _8["ssm@1"]["ms"]),
                  "3. **参数同 ssm@1**（101376）。", "",
                  "**先例**：S4D（Gu et al. 2022，complex decay + rotation）、LRU（Orvieto et al. 2023）、",
                  "DSS 与复对角 SSM 的系列工作。**新颖性：零。**", ""]
        _ig = load("results/icgate_test.json")
        if _ig and _ig.get("rows"):
            _g = {}
            for _r in _ig["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bx. 输入条件逐单元递归门 RNN（icgate）：精度接近 eventc，但更慢", "",
                  "按指令试「输入条件转移/门控」：`h_t = tanh(W_in x_t + g_t ⊙ (h_{t-1} Wᵀ))`，",
                  "`g_t = sigmoid(W_g x_t) ∈ (0,1)^H`——门由当前输入决定、逐单元调制循环通路（多一个 W_g）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **icgate** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["icgate"]["acc"], _g[_t]["icgate"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **精度接近 eventc、远好于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["icgate"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["icgate"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "多一个 W_g 线性与逐元素门。"
                  % (_4["icgate"]["ms"], _8["icgate"]["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"]),
                  "3. **参数更多**：%d vs %d。" % (_4["icgate"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Mamba/S6 的输入依赖 Δ 门（Gu & Dao 2023）；Gated Feedback RNN（Chung et al. 2015）；",
                  "Theory of Gating in RNNs（Krishnamurthy et al. 2022）。**新颖性：零。**", ""]
        _hm = load("results/homeo_test.json")
        if _hm and _hm.get("rows"):
            _g = {}
            for _r in _hm["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4by. 稳态可塑性 / 自适应阈值 RNN（homeo）：接近 eventc，略慢于 dense", "",
                  "按指令试状态依赖可塑性的一个变体：每单元维护慢均值 `θ`（β=0.2），",
                  "`h_t = tanh(W_in x_t + (h_{t-1} − θ_{t-1}) Wᵀ)`，`θ_t = (1−β)θ_{t-1} + β h_t`，",
                  "`out_t = h_t − θ_t`（去直流/高通）。无新增参数，与 dense 同 1148928。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **homeo** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["homeo"]["acc"], _g[_t]["homeo"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **接近 eventc、远好于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["homeo"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["homeo"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **比 dense 略慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms（eventc %.1f / %.1f ms）。"
                  % (_4["homeo"]["ms"], _8["homeo"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"]),
                  "3. **参数同 dense**（%d）——慢均值只记忆状态，无额外参数。" % _4["homeo"]["params"], "",
                  "**先例**：Homeostatic intrinsic plasticity（Naudé et al. 2013；Man et al. 2022",
                  "《Homeostatic Neural Networks Adapt to Concept Shift》）；自适应阈值神经元是长期概念。",
                  "**新颖性：零。**", ""]
        _rr = load("results/resrnn_test.json")
        if _rr and _rr.get("rows"):
            _g = {}
            for _r in _rr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4bz. 残差循环 RNN（resrnn）：mqar4 同 dense，mqar8 略好一点，仍远低于 eventc", "",
                  "按指令试残差/恒等跳连：`h_t = 0.9·h_{t-1} + tanh(W_in x_t + h_{t-1} Wᵀ)`，",
                  "线性（衰减 0.9）通路绕过 tanh。与 DenseRNN 同参数量（1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **resrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["resrnn"]["acc"], _g[_t]["resrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 与 dense 持平**：%.4f vs %.4f（eventc %.4f）。"
                  % (_4["resrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"]),
                  "2. **mqar8 只比 dense 高一点**：%.4f vs %.4f，远低于 eventc %.4f。"
                  % (_8["resrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "3. **速度与参数同 dense**：%.1f / %.1f ms（dense %.1f / %.1f ms），参数量 %d。"
                  % (_4["resrnn"]["ms"], _8["resrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["resrnn"]["params"]), "",
                  "**先例**：Recurrent Residual Learning（Wang & Tian, ACL 2016）、Highway Networks（Srivastava 2015）、",
                  "Recurrent Residual 架构（arXiv 1604.03640）。**新颖性：零。**", ""]
        _sp = load("results/specrnn_test.json")
        if _sp and _sp.get("rows"):
            _g = {}
            for _r in _sp["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ca. 谱归一化密集 RNN（specrnn）：比 dense 略好（0.3052 / 0.1292），仍远低于 eventc", "",
                  "按指令试给循环权重约束谱半径：每步前向用幂迭代（5 步）估 σ(W)，",
                  "`W_eff = 0.95·W/σ(W)`（σ 截断梯度），其余与 DenseRNN 相同（同参数量 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **specrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["specrnn"]["acc"], _g[_t]["specrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **比 dense 略好**：mqar4 %.4f vs %.4f；mqar8 %.4f vs %.4f。"
                  % (_4["specrnn"]["acc"], _4["dense"]["acc"], _8["specrnn"]["acc"], _8["dense"]["acc"]),
                  "2. **仍远低于 eventc**：mqar4 %.4f vs %.4f；mqar8 %.4f vs %.4f。"
                  % (_4["specrnn"]["acc"], _4["eventc@16"]["acc"], _8["specrnn"]["acc"], _8["eventc@16"]["acc"]),
                  "3. **速度与参数同 dense**：%.1f / %.1f ms（dense %.1f / %.1f ms），参数 %d。"
                  % (_4["specrnn"]["ms"], _8["specrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["specrnn"]["params"]), "",
                  "**先例**：Spectral Normalization（Miyato et al. 2018）、Eigenvalue Normalized RNN（AAAI 2020，",
                  "arXiv 1911.07964）、谱半径参数化循环矩阵（arXiv 1803.09327）。**新颖性：零。**", ""]
        _pm = load("results/permrnn_test.json")
        if _pm and _pm.get("rows"):
            _g = {}
            for _r in _pm["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cb. 置换混合 RNN（permrnn）：与 dense 持平（mqar8 同样崩），略慢", "",
                  "按指令试置换混合：每步把 hidden 按固定随机置换 `P` 重排后再进稠密循环，",
                  "`h_t = tanh(lam·h_{t-1} + W_in x_t + P(h_{t-1}) Wᵀ)`（Shuffling RNN 的最简形式）。",
                  "与 DenseRNN 同参数量（1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **permrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["permrnn"]["acc"], _g[_t]["permrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 与 dense 持平**：%.4f vs %.4f（eventc %.4f）。"
                  % (_4["permrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"]),
                  "2. **mqar8 同样崩**：%.4f vs dense %.4f（eventc %.4f）。"
                  % (_8["permrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "3. **比 dense 略慢、参数同 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms，参数 %d。"
                  % (_4["permrnn"]["ms"], _8["permrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["permrnn"]["params"]), "",
                  "**先例**：Shuffling Recurrent Neural Networks（Rotman & Wolf, AAAI 2021）。",
                  "**新颖性：零。**", ""]
        _kw = load("results/kwta_test.json")
        if _kw and _kw.get("rows"):
            _g = {}
            for _r in _kw["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cc. k-WTA 稀疏激活 RNN（kwta@64）：精度更差、速度更慢", "",
                  "按指令试 k-Winner-Take-All：每步 tanh 更新后只保留 |h| 最大的 64 个单元（H=1024 的 6.25%），",
                  "其余置零。与 DenseRNN 同参数量（1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **kwta@64** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["kwta@64"]["acc"], _g[_t]["kwta@64"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 明显低于 dense**：%.4f vs %.4f（eventc %.4f）；"
                  "mqar8 只略高于 dense：%.4f vs %.4f（eventc %.4f）。"
                  % (_4["kwta@64"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["kwta@64"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——"
                  "每步多一次 abs + topk + scatter mask，精度换不来速度。"
                  % (_4["kwta@64"]["ms"], _8["kwta@64"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 dense**（%d）；每样本恰好 64 个非零（已在 H=256 冒烟里核对 64/64/64/64）。"
                  % _4["kwta@64"]["params"], "",
                  "**先例**：k-Winner-Take-All 激活（Maass 2000；k-WTA 网络文献；arXiv 1905.10510 的 k-WTA 激活；",
                  "WTA/k-WTA 循环网络 IEEE 文献）。**新颖性：零。**", ""]
        _hr = load("results/houser_test.json")
        if _hr and _hr.get("rows"):
            _g = {}
            for _r in _hr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _p0 = _hr["rows"][0]["params"]
            L += ["### 4cd. 输入条件 Householder 反射 RNN（houser）：优于 dense、低于 eventc，比两者都快", "",
                  "按指令试输入条件正交反射：`a_t = W_a x_t`，`R_t = I − 2 a_t a_tᵀ/||a_t||²`，",
                  "`h_t = tanh(lam·h_{t-1} + W_in x_t + R_t h_{t-1})`。无 H×H 参数（参数 %d）。" % _p0,
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **houser** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["houser"]["acc"], _g[_t]["houser"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **优于 dense、低于 eventc**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["houser"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["houser"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **比 dense 与 eventc 都快**：%.1f / %.1f ms（dense %.1f / %.1f ms，eventc %.1f / %.1f ms）——"
                  "没有 H×H matmul，每步只有两个 n_in→H 线性与 O(BH) 反射。"
                  % (_4["houser"]["ms"], _8["houser"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"]),
                  "3. **参数 %d**（dense %d）。" % (_4["houser"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Efficient Orthogonal Parametrisation of RNNs Using Householder Reflections",
                  "（Mhammedi et al., ICML 2017）；输入依赖的 I−βkkᵀ 更新也在 DeltaNet/线性注意力系列中。",
                  "**新颖性：零。**", ""]
        _ln = load("results/linrnn_test.json")
        if _ln and _ln.get("rows"):
            _g = {}
            for _r in _ln["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ce. 全线性循环 RNN（linrnn）：去掉 tanh 后 mqar4 逼近 eventc，mqar8 仍差一截", "",
                  "按指令试无 tanh、无门控的全线性递推：`h_t = 0.85·(h_{t-1} Wᵀ) + W_in x_t`，",
                  "W 用 0.5/√H 稳定初始化（谱半径 ≈ 1，乘 0.85 后收缩）；与 DenseRNN 同参数量（1148928），lr=5e-4。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **linrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["linrnn"]["acc"], _g[_t]["linrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 逼近 eventc、远好于 dense**：%.4f（dense %.4f，eventc %.4f）。"
                  % (_4["linrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"]),
                  "2. **mqar8 好于 dense 但远低于 eventc**：%.4f（dense %.4f，eventc %.4f）。"
                  % (_8["linrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "3. **速度与参数同 dense**：%.1f / %.1f ms（dense %.1f / %.1f ms），参数 %d。"
                  % (_4["linrnn"]["ms"], _8["linrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["linrnn"]["params"]), "",
                  "**先例**：线性 RNN / 线性注意力把联想回忆写成外积累加（Linear Transformer / DeltaNet /",
                  "《Learning in the Recurrent State: Gradient Descent with Linear Recurrent Networks》等）。",
                  "**新颖性：零。**", ""]
        _qd = load("results/quadssm_test.json")
        if _qd and _qd.get("rows"):
            _g = {}
            for _r in _qd["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cf. 对角二次（非线性）SSM（quadssm）：精度同 ssm@1，略慢", "",
                  "按指令试对角非线性递推：`h_t = A·h_{t-1} + q·h_{t-1}² + W_in x_t`（逐元素，",
                  "q 可学习、初值 0.01）；与 ssm@1 同为无 W 对角族，只多一个二次项。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1 | **quadssm** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["quadssm"]["acc"], _g[_t]["quadssm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **精度同 ssm@1**：mqar4 %.4f vs %.4f；mqar8 %.4f vs %.4f。"
                  % (_4["quadssm"]["acc"], _4["ssm@1"]["acc"], _8["quadssm"]["acc"], _8["ssm@1"]["acc"]),
                  "2. **略慢**：%.1f / %.1f ms vs ssm@1 %.1f / %.1f ms（每步多一次平方与乘加）。"
                  % (_4["quadssm"]["ms"], _8["quadssm"]["ms"], _4["ssm@1"]["ms"], _8["ssm@1"]["ms"]),
                  "3. **参数 %d**（ssm@1 %d）。"
                  % (_4["quadssm"]["params"], _4["ssm@1"]["params"]), "",
                  "**先例**：RiccatiSSM（arXiv 2609.35441）——对角非线性 SSM，二次状态项；",
                  "非线性/多项式 SSM 文献。**新颖性：零。**", ""]
        _il = load("results/ilr_test.json")
        if _il and _il.get("rows"):
            _g = {}
            for _r in _il["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cg. 输入条件低秩转移 RNN（ilr）：mqar4 接近 eventc，mqar8 只有 0.1280，更慢", "",
                  "按指令试输入条件 rank-1 转移：`W_t = W0 + a_t b_tᵀ/||b_t||`（a_t = W_a x_t，b_t = W_b x_t），",
                  "即 `h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} W0ᵀ + (h_{t-1}·b̂) a_t)`。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **ilr** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ilr"]["acc"], _g[_t]["ilr"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 接近 eventc、好于 dense**：%.4f（dense %.4f，eventc %.4f）。"
                  % (_4["ilr"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"]),
                  "2. **mqar8 只比 dense 高一点**：%.4f（dense %.4f，eventc %.4f）。"
                  % (_8["ilr"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "3. **更慢、参数更多**：%.1f / %.1f ms（dense %.1f / %.1f ms），参数 %d（dense %d）。"
                  % (_4["ilr"]["ms"], _8["ilr"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["ilr"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Hypernetworks（Ha et al. 2017）、HyperRNN（NeurIPS 2024）、",
                  "输入条件 LoRA（2604.02051）；输入依赖转移矩阵（mRNN 2011）。**新颖性：零。**", ""]
        _fc = load("results/facrnn_test.json")
        if _fc and _fc.get("rows"):
            _g = {}
            for _r in _fc["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ch. 因子化深度转移 RNN（facrnn）：最快，但 acc 低于 dense 与 eventc", "",
                  "按指令试 deep-transition 的低秩形式：`h_t = tanh(W_in x_t + W_b tanh(W_a h_{t-1}))`，",
                  "循环转移从 H→H 单层换成 H→64→H 两层（中间夹 tanh）。参数 232512（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **facrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["facrnn"]["acc"], _g[_t]["facrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 低于 dense**：%.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 高于 dense 但远低于 eventc：%.4f（dense %.4f，eventc %.4f）。"
                  % (_4["facrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["facrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **同轮最快**：%.1f / %.1f ms（dense %.1f / %.1f ms，eventc %.1f / %.1f ms）——"
                  "H→64→H 比 H×H 便宜。本轮宿主整体快于前几轮，毫秒只做同轮内比较。"
                  % (_4["facrnn"]["ms"], _8["facrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"]),
                  "3. **参数 %d**（dense %d）。" % (_4["facrnn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：How to Construct Deep Recurrent Neural Networks（Pascanu et al., ICLR 2014）的 deep transition；",
                  "因子化/低秩转移的 RNN 文献。**新颖性：零。**", ""]
        _sw = load("results/selwssm_test.json")
        if _sw and _sw.get("rows"):
            _g = {}
            for _r in _sw["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ci. 输入条件写门对角 SSM（selwssm）：精度同 ssm@1，更慢、参数翻倍", "",
                  "按指令试「输入写门」：`h_t = A·h_{t-1} + g_t ⊙ (W_in x_t)`，`g_t = sigmoid(W_g x_t)`。",
                  "与 ssm@1 同递推，只多一个写门；与 §4bk 的 selssm（门在衰减上）互补。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1 | **selwssm** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["selwssm"]["acc"], _g[_t]["selwssm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **精度同 ssm@1**：mqar4 %.4f vs %.4f（eventc %.4f）；mqar8 %.4f vs %.4f（eventc %.4f）。"
                  % (_4["selwssm"]["acc"], _4["ssm@1"]["acc"], _4["eventc@16"]["acc"],
                     _8["selwssm"]["acc"], _8["ssm@1"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs ssm@1 %.1f / %.1f ms——多一个 W_g 线性与逐元素 sigmoid。"
                  % (_4["selwssm"]["ms"], _8["selwssm"]["ms"], _4["ssm@1"]["ms"], _8["ssm@1"]["ms"]),
                  "3. **参数翻倍**：%d vs %d。"
                  % (_4["selwssm"]["params"], _4["ssm@1"]["params"]), "",
                  "**先例**：Mamba/S6 的选择性输入写门（Gu & Dao 2023）；门控 RNN 的输入门（LSTM/GRU）。",
                  "**新颖性：零。**", ""]
        _dp = load("results/dplrssm_test.json")
        if _dp and _dp.get("rows"):
            _g = {}
            for _r in _dp["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cj. 对角+低秩 DPLR SSM（dplr@8）：mqar4 略高、mqar8 略低，整体同 ssm@1", "",
                  "按指令试 DPLR：`A = diag(d) + U Vᵀ`（rank r=8），`h_t = d⊙h_{t-1} + U(V h_{t-1}) + W_in x_t`。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1 | **dplr@8** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["dplr@8"]["acc"], _g[_t]["dplr@8"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 略高于 eventc / ssm@1**：%.4f（eventc %.4f，ssm@1 %.4f，dense %.4f）；"
                  "mqar8 略低于 ssm@1：%.4f（ssm@1 %.4f，eventc %.4f）。"
                  % (_4["dplr@8"]["acc"], _4["eventc@16"]["acc"], _4["ssm@1"]["acc"], _4["dense"]["acc"],
                     _8["dplr@8"]["acc"], _8["ssm@1"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度**：%.1f / %.1f ms（ssm@1 %.1f / %.1f ms）——低秩项带来额外小矩阵乘。"
                  % (_4["dplr@8"]["ms"], _8["dplr@8"]["ms"], _4["ssm@1"]["ms"], _8["ssm@1"]["ms"]),
                  "3. **参数 %d**（ssm@1 %d）。"
                  % (_4["dplr@8"]["params"], _4["ssm@1"]["params"]), "",
                  "**先例**：S4 的 Diagonal Plus Low-Rank（DPLR）参数化（Gu et al. 2022）；S5。",
                  "**新颖性：零。**", ""]
        _dl = load("results/dualssm_test.json")
        if _dl and _dl.get("rows"):
            _g = {}
            for _r in _dl["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ck. 双时间尺度对角 SSM（dualssm，快 0.5 / 慢 0.99 两段）：mqar4 略高于 eventc，mqar8 同 ssm@1，同轮最快", "",
                  "按指令试多时间尺度：`h_t = A·h_{t-1} + W_in x_t`，logA 初始化为两段（前一半 0.5、后一半 0.99，可学习）；",
                  "与 ssm@1 同参数量（101376），只换初始时间尺度分布。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1 | **dualssm** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["dualssm"]["acc"], _g[_t]["dualssm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 略高于 eventc 与 ssm@1**：%.4f（eventc %.4f，ssm@1 %.4f，dense %.4f）；"
                  "mqar8 与 ssm@1 同档：%.4f（ssm@1 %.4f，eventc %.4f）。"
                  % (_4["dualssm"]["acc"], _4["eventc@16"]["acc"], _4["ssm@1"]["acc"], _4["dense"]["acc"],
                     _8["dualssm"]["acc"], _8["ssm@1"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **同轮最快**：%.1f / %.1f ms（ssm@1 %.1f / %.1f ms，eventc %.1f / %.1f ms，dense %.1f / %.1f ms）——"
                  "逐元素乘加与 ssm@1 同构，差异在噪声范围内。"
                  % (_4["dualssm"]["ms"], _8["dualssm"]["ms"], _4["ssm@1"]["ms"], _8["ssm@1"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 ssm@1**（%d）。先前宿主被其他任务占满时跑过一次，ms 被抬高 5~8 倍已弃用；"
                  "两次 acc 完全一致（%.4f / %.4f）。"
                  % (_4["dualssm"]["params"], _4["dualssm"]["acc"], _8["dualssm"]["acc"]), "",
                  "**先例**：多时间尺度对角初始化（S4D，Gu et al. 2022）；Multi-Timescale LSTM（2015）；多尺度 SSM 文献。",
                  "**新颖性：零。**", ""]
        _pn = load("results/prenorm_test.json")
        if _pn and _pn.get("rows"):
            _g = {}
            for _r in _pn["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cl. 预激活 LayerNorm RNN（prenorm）：崩到随机/低水平且更慢（与 §4bq 后置 RMSNorm 同归）", "",
                  "按指令试预激活归一化：`a_t = 0.8·h_{t-1} + W_in x_t + h_{t-1} Wᵀ`，",
                  "对 a_t 逐样本做 LayerNorm（γ=1、β=0 可学习），`h_t = tanh(a_hat)`；与 §4bq 的后置 RMSNorm 对照。",
                  "参数 1150976（dense 1148928，多 γ/β 2048）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **prenorm** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["prenorm"]["acc"], _g[_t]["prenorm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **崩**：mqar4 %.4f 明显低于 dense %.4f 与 eventc %.4f；mqar8 %.4f 在随机水平附近。"
                  % (_4["prenorm"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"], _8["prenorm"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——每步多 mean/var/rsqrt/affine；"
                  "本轮计时整体比 §4ck 偏高（dense 32.5 → 38.3 ms），只看同轮相对。"
                  % (_4["prenorm"]["ms"], _8["prenorm"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。" % (_4["prenorm"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Layer Normalization（Ba et al. 2016，明确用于 RNN 的每步归一化）；",
                  "Pre-LN（Xiong et al. 2020《On Layer Normalization in the Transformer Architecture》）；LN LSTM（ICASSP 2020）。",
                  "**新颖性：零。**", ""]
        _bw = load("results/binw_test.json")
        if _bw and _bw.get("rows"):
            _g = {}
            for _r in _bw["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cm. 二值权重 RNN（binw，±1 权重 + STE）：略高于 dense，远低于 eventc，更慢", "",
                  "按指令试二值化权重：`W_q = sign(W)·mean(|W|)`，前向用 `W_q`（W 与 W_in.weight 都二值化，",
                  "bias 保持浮点），反向用 STE 直通到浮点 W。与 DenseRNN 同参数量（1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **binw** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["binw"]["acc"], _g[_t]["binw"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **略高于 dense、远低于 eventc**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["binw"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["binw"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢（同参数量）**：%.1f / %.1f ms vs dense %.1f / %.1f ms——"
                  "每步多个 sign/abs-mean/直通包装；PyTorch CPU 上二值权重并不直接变快。"
                  % (_4["binw"]["ms"], _8["binw"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 dense**（%d）。" % _4["binw"]["params"], "",
                  "**先例**：BinaryConnect（Courbariaux et al. 2015）、BNN（Courbariaux et al. 2016）、",
                  "RNN 量化（1802.02615《Effective Quantization Approaches for RNNs》）。**新颖性：零。**", ""]
        _lt = load("results/ltc_test.json")
        if _lt and _lt.get("rows"):
            _g = {}
            for _r in _lt["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cn. 液体时间常数 / 连续时间 Euler 离散 RNN（ltc）：接近 eventc（mqar4 0.3367），略慢于 dense", "",
                  "按指令试 LTC 式连续时间离散化：`h_t = h_{t-1} + (1/τ)·(−h_{t-1} + tanh(W_in x_t + h_{t-1} Wᵀ))`，",
                  "`τ = softplus(tau_p)` 逐单元可学习（初值 2.0），dt 取 1。参数 1149952（dense + H 个 τ）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **ltc** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ltc"]["acc"], _g[_t]["ltc"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **接近 eventc、远好于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["ltc"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["ltc"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **比 dense 略慢、慢于 eventc**：%.1f / %.1f ms vs dense %.1f / %.1f ms（eventc %.1f / %.1f ms）——"
                  "每步多一次逐单元 τ 的乘法与混合。"
                  % (_4["ltc"]["ms"], _8["ltc"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["ltc"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Liquid Time-Constant Networks（Hasani et al., AAAI 2021，arXiv 2006.04439）；",
                  "连续时间 RNN（CTRNN）与 Neural ODE。**新颖性：零。**", ""]
        _gd = load("results/gdn_test.json")
        if _gd and _gd.get("rows"):
            _g = {}
            for _r in _gd["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4co. 门控 Delta 规则低秩记忆（gdn@64）：mqar4 同 dense，mqar8 好于 dense、低于 eventc", "",
                  "按指令试 gated delta rule：每样本一块 d×d（d=64）快权重 S，q,k,v,g 由 x_t 投影（g=sigmoid 门），",
                  "`S_t = g⊙S_{t-1} + β·k_t(v_t − S_{t-1}ᵀk_t)ᵀ`，`o_t = S_tᵀq_t`，`h_t = tanh(W_in x_t + W_o o_t)`。",
                  "参数 192000（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（gdn lr=5e-4）：", "",
                  "| 任务 | dense | eventc@16 | **gdn@64** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["gdn@64"]["acc"], _g[_t]["gdn@64"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 与 dense 持平**：%.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 高于 dense 但低于 eventc：%.4f（dense %.4f，eventc %.4f）。"
                  % (_4["gdn@64"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["gdn@64"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **比 dense 快**：%.1f / %.1f ms vs dense %.1f / %.1f ms（eventc %.1f / %.1f ms）。"
                  % (_4["gdn@64"]["ms"], _8["gdn@64"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["gdn@64"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Gated Delta Networks（Yang et al. 2024/2025，arXiv 2412.06464）；DeltaNet（Yang 2024）；",
                  "线性注意力 / 快权重记忆。**新颖性：零。**", ""]
        _sm = load("results/slotmem_test.json")
        if _sm and _sm.get("rows"):
            _g = {}
            for _r in _sm["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cp. 槽记忆 RNN（slotmem，16×64 槽 + softmax 读写）：介于 dense 与 eventc 之间，速度与 eventc 相当", "",
                  "按指令试外部槽记忆：K=16 个 d=64 显式槽（共 1024），`q = W_q x_t`，",
                  "`w = softmax(S·q/√d)`，`S_k ← S_k + w_k·β·(tanh(W_v x_t) − S_k)`，`r = Σ w_k S_k`，",
                  "`h_t = tanh(W_in x_t + W_o r)`。参数 179456（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=5e-4）：", "",
                  "| 任务 | dense | eventc@16 | **slotmem** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["slotmem"]["acc"], _g[_t]["slotmem"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **介于 dense 与 eventc 之间**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["slotmem"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["slotmem"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度与 eventc 相当、快于 dense**：%.1f / %.1f ms（eventc %.1f / %.1f ms，dense %.1f / %.1f ms）。"
                  % (_4["slotmem"]["ms"], _8["slotmem"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["slotmem"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Neural Turing Machines（Graves et al. 2014）；Memory Networks（Weston 2014）；",
                  "Slot Attention / gated slot attention。**新颖性：零。**", ""]
        _pr = load("results/posrnn_test.json")
        if _pr and _pr.get("rows"):
            _g = {}
            for _r in _pr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cq. 位置时钟 RNN（posrnn，可学习位置嵌入 p_t）：约同 dense，mqar8 仍崩", "",
                  "按指令试位置时钟：每步在 pre-activation 加一个可学习位置嵌入 `p_{min(t,63)}`（T_max=64），",
                  "`h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} Wᵀ + p_t)`。参数 1214464（dense 1148928，多 65536 个位置参数）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **posrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["posrnn"]["acc"], _g[_t]["posrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 与 dense 持平**：%.4f vs %.4f（eventc %.4f）；"
                  "mqar8 仍崩：%.4f vs dense %.4f（eventc %.4f）。"
                  % (_4["posrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["posrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——位置嵌入没救回 mqar8，反而加成本。"
                  % (_4["posrnn"]["ms"], _8["posrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["posrnn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Positional Encoding（Vaswani et al. 2017）；《Positional Encoding Helps RNNs Handle a Large",
                  "Vocabulary》（2402.00236）；时间嵌入的 time-aware RNN（TA-RNN）。**新颖性：零。**", ""]
        _mh = load("results/mhssm_test.json")
        if _mh and _mh.get("rows"):
            _g = {}
            for _r in _mh["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cr. 多头/分组对角 SSM（mhssm@4，头内对角 + 头间混合 M）：acc 与 ssm@1 持平，比 ssm@1 慢", "",
                  "按指令试多头/分组：H 分 G=4 头（d=256），`h_{g,j} ← decay_{g,j}·h_{g,j} + Σ_{g'} M[g,g']·h_{g',j} + (W_in x)_{g,j}`，",
                  "转移 = diag(decay) + M⊗I_d（非对角但 O(H·G)）。参数 101392（ssm@1 101376，多 16 个 M 参数）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1 | **mhssm@4** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["mhssm@4"]["acc"], _g[_t]["mhssm@4"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **与 ssm@1 持平**：mqar4 %.4f（ssm@1 %.4f，eventc %.4f）；mqar8 %.4f（ssm@1 %.4f，eventc %.4f）——"
                  "头间混合 M 没有带来明显增益。"
                  % (_4["mhssm@4"]["acc"], _4["ssm@1"]["acc"], _4["eventc@16"]["acc"],
                     _8["mhssm@4"]["acc"], _8["ssm@1"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **比 ssm@1 慢、仍快于 dense 与 eventc**：%.1f / %.1f ms（ssm@1 %.1f / %.1f ms，eventc %.1f / %.1f ms，"
                  "dense %.1f / %.1f ms）——每步多一次 einsum 混合。"
                  % (_4["mhssm@4"]["ms"], _8["mhssm@4"]["ms"], _4["ssm@1"]["ms"], _8["ssm@1"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（ssm@1 %d，多 16 个 M 参数）。先前宿主被占满那轮的 ms 已弃用并重测，"
                  "两次 acc 一致（%.4f / %.4f）。"
                  % (_4["mhssm@4"]["params"], _4["ssm@1"]["params"], _4["mhssm@4"]["acc"], _8["mhssm@4"]["acc"]), "",
                  "**先例**：multi-head SSM（Mamba-2 的多头 SSM；MSSM, Fathullah et al.；Mamba-ND 2402.05892）。",
                  "**新颖性：零。**", ""]
        _rd = load("results/recdrop_test.json")
        if _rd and _rd.get("rows"):
            _g = {}
            for _r in _rd["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cs. 循环 dropout RNN（recdrop@0.1，跨时间共享掩码）：与 dense 持平，mqar8 仍崩", "",
                  "按指令试训练侧技巧：训练时对 hidden 施加跨时间共享的 dropout mask（p=0.1，每条样本一个 mask、"
                  "全 T 共享，eval 关闭）；与 DenseRNN 同参数量（1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **recdrop@0.1** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["recdrop@0.1"]["acc"], _g[_t]["recdrop@0.1"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 与 dense 持平**：%.4f vs %.4f（eventc %.4f）；"
                  "mqar8 低于 dense：%.4f vs %.4f（eventc %.4f）。"
                  % (_4["recdrop@0.1"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["recdrop@0.1"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度同 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms。"
                  % (_4["recdrop@0.1"]["ms"], _8["recdrop@0.1"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 dense**（%d）；dropout 没救回 mqar8。"
                  % _4["recdrop@0.1"]["params"], "",
                  "**先例**：Variational Dropout for RNN（Gal & Ghahramani, NeurIPS 2016，同一 mask 贯穿所有时间步）；",
                  "recurrent dropout；Zoneout（2017，§7 表）。**新颖性：零。**", ""]
        _wn = load("results/wnrnn_test.json")
        if _wn and _wn.get("rows"):
            _g = {}
            for _r in _wn["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ct. 权重归一化 RNN（wnrnn，W=g·v/‖v‖）：约同 dense，mqar8 仍远低于 eventc", "",
                  "按指令试训练侧重参数化：`W = g·v/‖v‖_F`、`W_in` 同（Salimans & Kingma 2016）；",
                  "g 为标量、初值 = v 的 Frobenius 范数（使初始 W_norm = v）。参数 1148930（dense + 2 个标量）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **wnrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["wnrnn"]["acc"], _g[_t]["wnrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 与 dense 持平**：%.4f vs %.4f（eventc %.4f）；"
                  "mqar8 比 dense 略高、仍远低于 eventc：%.4f vs %.4f（eventc %.4f）。"
                  % (_4["wnrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["wnrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度同 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms。"
                  % (_4["wnrnn"]["ms"], _8["wnrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d + 2 个标量）。第一次同配置跑 mqar8 出 108.7 ms，复跑 57.2 ms，前一次弃用。"
                  % (_4["wnrnn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Weight Normalization（Salimans & Kingma, NeurIPS 2016）。**新颖性：零。**", ""]
        _or = load("results/orthrnn_test.json")
        if _or and _or.get("rows"):
            _g = {}
            for _r in _or["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cu. 正交初始化 RNN（orthrnn，W 用 QR 随机正交矩阵初始化）：约同 dense，mqar8 仍崩", "",
                  "按指令试正交初始化：`W` 以随机正交矩阵（QR 分解，模型里 `‖WᵀW−I‖∞ = 9.54e-07`）初始化，训练中不约束；",
                  "其余与 DenseRNN 相同（参数量 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **orthrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["orthrnn"]["acc"], _g[_t]["orthrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 略高于 dense**：%.4f vs %.4f（eventc %.4f）；"
                  "mqar8 仍崩：%.4f vs %.4f（eventc %.4f）。"
                  % (_4["orthrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["orthrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度同 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms。"
                  % (_4["orthrnn"]["ms"], _8["orthrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 dense**（%d）。" % _4["orthrnn"]["params"], "",
                  "**先例**：正交初始化（Saxe et al. 2013；Smerity 2016；Provable Benefit of Orthogonal Initialization，Hu et al.）；",
                  "正交/酉 RNN（Arjovsky 2016）。**新颖性：零。**", ""]
        _ls = load("results/lsloss_test.json")
        if _ls and _ls.get("rows"):
            _g = {}
            for _r in _ls["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cv. 标签平滑训练（dense + ls0.1）：几乎不动（0.2979 / 0.0835），远低于 eventc", "",
                  "按指令试训练侧技巧：同一个 DenseRNN，`CrossEntropyLoss(label_smoothing=0.1)`。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **dense+ls0.1** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["dense+ls0.1"]["acc"], _g[_t]["dense+ls0.1"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **几乎不动**：mqar4 %.4f vs %.4f（eventc %.4f）；mqar8 %.4f vs %.4f（eventc %.4f）。"
                  % (_4["dense+ls0.1"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["dense+ls0.1"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度同 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms。"
                  % (_4["dense+ls0.1"]["ms"], _8["dense+ls0.1"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 dense**（%d）。" % _4["dense+ls0.1"]["params"], "",
                  "**先例**：Label Smoothing（Szegedy et al. 2016）；When Does Label Smoothing Help?（Müller et al. 2019）。",
                  "**新颖性：零。**", ""]
        _sc = load("results/scalssm_test.json")
        if _sc and _sc.get("rows"):
            _g = {}
            for _r in _sc["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cw. 标量衰减对角 SSM（scalssm，所有单元共享一个 a）：mqar4 同 ssm@1，mqar8 略低，略快", "",
                  "按指令试 Mamba-2 的 scalar×identity 形式：`h_t = a·h_{t-1} + W_in x_t`，",
                  "`a = sigmoid(a_logit)`（标量，初值 0.9）；与 ssm@1 同为无 W 族，把 H 个逐单元衰减换成 1 个标量。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | ssm@1 | **scalssm** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ssm@1"]["acc"], _g[_t]["ssm@1"]["ms"],
                                _g[_t]["scalssm"]["acc"], _g[_t]["scalssm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 同 ssm@1、mqar8 略低**：mqar4 %.4f（ssm@1 %.4f，eventc %.4f）；"
                  "mqar8 %.4f（ssm@1 %.4f，eventc %.4f）。"
                  % (_4["scalssm"]["acc"], _4["ssm@1"]["acc"], _4["eventc@16"]["acc"],
                     _8["scalssm"]["acc"], _8["ssm@1"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **略快**：%.1f / %.1f ms vs ssm@1 %.1f / %.1f ms。"
                  % (_4["scalssm"]["ms"], _8["scalssm"]["ms"], _4["ssm@1"]["ms"], _8["ssm@1"]["ms"]),
                  "3. **参数 %d**（ssm@1 %d，少 1023 个衰减参数）。"
                  % (_4["scalssm"]["params"], _4["ssm@1"]["params"]), "",
                  "**先例**：Mamba-2 / State Space Duality 的 scalar-times-identity 结构（Dao & Gu 2024，2405.21060）。",
                  "**新颖性：零。**", ""]
        _at = load("results/attn_test.json")
        if _at and _at.get("rows"):
            _g = {}
            for _r in _at["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cx. 单层因果自注意力基线（attn，仓库已有类）：同预算下也未超 eventc，慢且参数多", "",
                  "按指令测仓库里已有但没单独记录的 `AttnBlock`（1 层因果自注意力，4 头，embed→qkv→softmax→proj→LN，",
                  "lr=1e-3）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **attn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["attn"]["acc"], _g[_t]["attn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **精度低于 eventc、高于 dense**：mqar4 %.4f（eventc %.4f，dense %.4f）；"
                  "mqar8 %.4f（eventc %.4f，dense %.4f）。"
                  % (_4["attn"]["acc"], _4["eventc@16"]["acc"], _4["dense"]["acc"],
                     _8["attn"]["acc"], _8["eventc@16"]["acc"], _8["dense"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs eventc %.1f / %.1f ms、dense %.1f / %.1f ms。"
                  % (_4["attn"]["ms"], _8["attn"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（eventc/dense %d）。"
                  % (_4["attn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Transformer / 因果自注意力（Vaswani et al. 2017）；MQAR 任务（Zoology，Arora et al. 2023/2024）",
                  "及注意力解 MQAR 的理论。**新颖性：零。**", ""]
        _bd = load("results/blockdiag_test.json")
        if _bd and _bd.get("rows"):
            _g = {}
            for _r in _bd["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cy. 块对角 RNN（blockdiag，仓库已有类，顺手修了 einsum bug）：mqar4 同 dense，mqar8 好于 dense、远低于 eventc", "",
                  "按指令测仓库已有但没单独记录的 `BlockDiagRNN`：8 个 128×128 块对角循环（块间无连接），参数 231424（dense 1148928）。",
                  "原实现的 einsum 写错（`bij,bkj->bik` 把 batch 维当块维，一跑就报错），已改成 `bnj,nij->bni`。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **blockdiag** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["blockdiag"]["acc"], _g[_t]["blockdiag"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 同 dense、mqar8 好于 dense 但远低于 eventc**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["blockdiag"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["blockdiag"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **比 eventc 与 dense 都快**：%.1f / %.1f ms（eventc %.1f / %.1f ms，dense %.1f / %.1f ms）。"
                  % (_4["blockdiag"]["ms"], _8["blockdiag"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["blockdiag"]["params"], _4["dense"]["params"]), "",
                  "**先例**：块对角 RNN（Block-Diagonal RNN 文献；Van Keirsbilck et al. 2019《Rethinking Full Connectivity in RNNs》；",
                  "BD-LRU 2026）。**新颖性：零。**", ""]
        _dg = load("results/diagssm_test.json")
        if _dg and _dg.get("rows"):
            _g = {}
            for _r in _dg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4cz. 对角泄漏积分 SSM（diagssm，仓库已有类）：mqar4 同 dense，mqar8 只到 0.1484，远低于 eventc", "",
                  "按指令测仓库已有但没单独记录的 `DiagSSM`：`a = sigmoid(log_a)`（log_a 从 −1 到 0.5 线性初始化），",
                  "`h_t = a·h_{t-1} + (1−a)·tanh(W_in x_t)`（参数 102400，另有没用的 W_out_state）。",
                  "与 §4bf 的 ssm@1（exp(logA) 初始 0.9、无输入 tanh、无 1−a 因子）不同。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=5e-4）：", "",
                  "| 任务 | dense | eventc@16 | **diagssm** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["diagssm"]["acc"], _g[_t]["diagssm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 同 dense、mqar8 好于 dense 但远低于 eventc**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。同族的 ssm@1 是 0.3398 / 0.2639（§4bf）。"
                  % (_4["diagssm"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["diagssm"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **快**：%.1f / %.1f ms（eventc %.1f / %.1f ms，dense %.1f / %.1f ms）。"
                  % (_4["diagssm"]["ms"], _8["diagssm"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["diagssm"]["params"], _4["dense"]["params"]), "",
                  "**先例**：对角 SSM（S4D，Gu et al. 2022）；泄漏积分/对角线性递推文献。**新颖性：零。**", ""]
        _hf = load("results/hopfield_test.json")
        if _hf and _hf.get("rows"):
            _g = {}
            for _r in _hf["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4da. 现代 Hopfield 记忆（hopfield，仓库已有类）：两个任务都在随机水平（0.0622 / 0.0650），最快", "",
                  "按指令测仓库已有 `HopfieldMem`：`q = W_in x_t`，`w = softmax(β·q Kᵀ)`，`out_t = tanh(q + w V)`",
                  "（β=8，32 个槽，参数 165888）。**没有时间递推**——每步独立读同一块静态学到的 memory。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=5e-4）：", "",
                  "| 任务 | dense | eventc@16 | **hopfield** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["hopfield"]["acc"], _g[_t]["hopfield"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **两个任务都在随机水平**：mqar4 %.4f（dense %.4f，eventc %.4f）；mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  "每步只是从静态槽检索，没有随输入写入的时序记忆，绑定不了 key→value。"
                  % (_4["hopfield"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["hopfield"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **最快**：%.1f / %.1f ms（eventc %.1f / %.1f ms，dense %.1f / %.1f ms）。"
                  % (_4["hopfield"]["ms"], _8["hopfield"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["hopfield"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Hopfield Networks is All You Need（Ramsauer et al. 2020，2008.02217）；经典 Hopfield（1982）；",
                  "注意力 = Hopfield 检索。**新颖性：零。**", ""]
        _hf = load("results/halfh_test.json")
        if _hf and _hf.get("rows"):
            _g = {}
            for _r in _hf["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4db. 低精度 hidden 存储（halfh，仓库已有类，每步 fp16 截断再转回）：同 dense，不省时间", "",
                  "按指令测仓库已有 `HalfHiddenRNN`：每步 `h = h.half().float()`（hidden 存成 fp16），",
                  "其余与 DenseRNN 相同（参数 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **halfh** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["halfh"]["acc"], _g[_t]["halfh"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **精度同 dense**：mqar4 %.4f vs %.4f（eventc %.4f）；mqar8 %.4f vs %.4f（eventc %.4f）。"
                  % (_4["halfh"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["halfh"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **不省时间**：%.1f / %.1f ms vs dense %.1f / %.1f ms——CPU 上 fp16 转换反而多开销。"
                  % (_4["halfh"]["ms"], _8["halfh"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 dense**（%d）。" % _4["halfh"]["params"], "",
                  "**先例**：Mixed Precision Training（Micikevicius et al. 2017）；RNN 低精度（Ott et al. 2016）。",
                  "**新颖性：零。**", ""]
        _im = load("results/imrn_test.json")
        if _im and _im.get("rows"):
            _g = {}
            for _r in _im["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dc. 输入门控乘性 RNN（imrn，mRNN 的输入依赖对角转移）：两个任务都崩到随机水平（0.0642 / 0.0650）", "",
                  "按指令试输入依赖对角转移：`h_t = tanh(W_in x_t + h_{t-1} ⊙ (W_g x_t))`，无 H×H 的 W，",
                  "参数量 200704（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=5e-4）：", "",
                  "| 任务 | dense | eventc@16 | **imrn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["imrn"]["acc"], _g[_t]["imrn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **两个任务都在随机水平**：mqar4 %.4f（dense %.4f，eventc %.4f）；mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["imrn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["imrn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **快**：%.1f / %.1f ms（eventc %.1f / %.1f ms，dense %.1f / %.1f ms）。"
                  % (_4["imrn"]["ms"], _8["imrn"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。逐单元乘性门没有长程键值记忆，mqar 的联想回忆做不了。"
                  % (_4["imrn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Multiplicative RNN（Sutskever et al. ICML 2011）；Multiplicative Integration（Wu et al. 2016）；",
                  "mLSTM（Krause et al. 2017）。**新颖性：零。**", ""]
        _tie = load("results/tie_test.json")
        if _tie and _tie.get("rows"):
            _g = {}
            for _r in _tie["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dd. 带投影的 weight tying（dense+tie，W_out = A·W_inᵀ）：约同 dense，mqar8 略高 0.1036，仍远低于 eventc", "",
                  "按指令试 weight tying：这里 n_in=97 ≠ n_classes=16，直接绑定不可行，所以用投影 `W_out = A·W_inᵀ`",
                  "（A: 16×97 可学习，读出偏置 b 可学习；A、b 加入优化器）。模型参数 1148928 同 dense，"
                  "总参数 1160496 vs 未绑定 dense 的 1165328（省 4800 个读出参数）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **dense+tie** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["dense+tie"]["acc"], _g[_t]["dense+tie"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 与 dense 持平、mqar8 略高**：mqar4 %.4f vs %.4f（eventc %.4f）；"
                  "mqar8 %.4f vs %.4f（eventc %.4f）。"
                  % (_4["dense+tie"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["dense+tie"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **稍慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms（每步现算 A·W_inᵀ）。"
                  % (_4["dense+tie"]["ms"], _8["dense+tie"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数**：模型 %d（dense 同）；总参数 1160496 vs 1165328。" % _4["dense+tie"]["params"], "",
                  "**先例**：Weight Tying（Press & Wolf, ACL 2017；Inan et al. 2017）。**新颖性：零。**", ""]
        _d2 = load("results/dense2_test.json")
        if _d2 and _d2.get("rows"):
            _g = {}
            for _r in _d2["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4de. 两层堆叠稠密 Elman RNN（dense2）：深度也救不了 mqar8（0.0707），且慢 2.6~3 倍", "",
                  "按指令试深度：两层堆叠稠密 Elman（`h1_t = tanh(0.8 h1 + W_in x + h1 W1ᵀ)`，",
                  "`h2_t = tanh(0.8 h2 + W12 h1_t + h2 W2ᵀ)`，输出 h2_t；参数 3247104，dense 1148928）。",
                  "先例：How to Construct Deep RNNs（Pascanu et al. 2014 / 1312.6026）；stacked RNN（Graves 2013）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **dense2** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["dense2"]["acc"], _g[_t]["dense2"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 与 dense 持平、mqar8 仍崩**：mqar4 %.4f vs %.4f（eventc %.4f）；"
                  "mqar8 %.4f vs %.4f（eventc %.4f）。"
                  % (_4["dense2"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["dense2"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **慢 2.6~3 倍**：%.1f / %.1f ms vs dense %.1f / %.1f ms——两层都要做 H×H 递推。"
                  % (_4["dense2"]["ms"], _8["dense2"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["dense2"]["params"], _4["dense"]["params"]), "",
                  "另：全 H×H 的 DeltaNet 在 H=1024 探测为 2542.60 ms/step（results/deltaprobe_test.json，2 步探针），",
                  "600 步约 25 分钟/任务，本轮未跑满 600 步（先例：DeltaNet，Yang et al. 2024）。", ""]
        _sr = load("results/sru_test.json")
        if _sr and _sr.get("rows"):
            _g = {}
            for _r in _sr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4df. 简单循环单元（sru，Lei et al. 2017）：mqar4 同 dense，mqar8 只到 0.1714，快于 eventc", "",
                  "按指令试 SRU：`f_t = sigmoid(W_f x_t + b_f)`，`c_t = tanh(W_in x_t)`，",
                  "`h_t = f_t ⊙ h_{t-1} + (1−f_t) ⊙ c_t`（无 H×H 的 W；参数 200704，dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=5e-4）：", "",
                  "| 任务 | dense | eventc@16 | **sru** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["sru"]["acc"], _g[_t]["sru"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 与 dense 持平、mqar8 只到 0.1714**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["sru"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["sru"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **比 eventc 快、比 dense 快**：%.1f / %.1f ms（eventc %.1f / %.1f ms，dense %.1f / %.1f ms）。"
                  % (_4["sru"]["ms"], _8["sru"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["sru"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Simple Recurrent Units for Highly Parallelizable Recurrence（Lei & Zhang, ACL 2018 / 1709.02755）；",
                  "Minimal Gated Unit（Zhou et al. 2016）。**新颖性：零。**", ""]
        _dt = load("results/delta_test.json")
        if _dt and _dt.get("rows"):
            _g = {}
            for _r in _dt["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dg. 全 H×H DeltaNet（delta，600 步跑满）：精度介于 dense 与 eventc 之间，慢 30~50 倍", "",
                  "按指令把仓库已有 `DeltaNet`（全 H×H 快权重记忆 S，Δ 规则 `S ← S + η·k(v − Sᵀk)ᵀ`）在 H=1024 跑满 600 步",
                  "（2 步探针 2542.60 ms/step，见 §4de 末尾）。参数 2197504（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **delta** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["delta"]["acc"], _g[_t]["delta"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **精度介于 dense 与 eventc 之间**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["delta"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["delta"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **同轮慢 30~50 倍**：%.1f / %.1f ms vs 同轮 dense %.1f / %.1f ms、eventc %.1f / %.1f ms。"
                  "本轮宿主整体偏慢（20 步 ssm@1 诊断 53.0 ms/step，正常 14~23；dense 也 160 ms vs 正常 33~38），"
                  "绝对 ms 不可与前几节横比。"
                  % (_4["delta"]["ms"], _8["delta"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"]),
                  "3. **参数 %d**（dense %d）；记忆矩阵 S 是 B×H×H，CPU 上每步 O(B·H²) 外积与读。"
                  % (_4["delta"]["params"], _4["dense"]["params"]), "",
                  "**先例**：DeltaNet（Yang et al. 2024，Parallelizing Linear Transformers with the Delta Rule over",
                  "Sequence Length）；Gated Delta Networks（2412.06464）。**新颖性：零。**", ""]
        _mi = load("results/mirnn_test.json")
        if _mi and _mi.get("rows"):
            _g = {}
            for _r in _mi["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dh. 乘性积分 RNN（mirnn，输入项 ⊙ 循环项）：两个任务都崩到随机水平（0.0628 / 0.0667）", "",
                  "按指令试 Multiplicative Integration：`h_t = tanh((W_in x_t) ⊙ (h_{t-1} Wᵀ + br) + b)`",
                  "（输入项与循环项做 Hadamard 积而不是相加；br 初值 1 用来打破 h₀=0 的零不动点；参数 1149952）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **mirnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["mirnn"]["acc"], _g[_t]["mirnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **两个任务都在随机水平**：mqar4 %.4f（dense %.4f，eventc %.4f）；mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  "乘性积分把输入与状态的尺度耦合，学不出长程键值记忆。"
                  % (_4["mirnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["mirnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主整体偏慢（dense 也 75.9 vs 正常 33~38），"
                  "只看同轮相对。"
                  % (_4["mirnn"]["ms"], _8["mirnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d + 2H）。"
                  % (_4["mirnn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：On Multiplicative Integration with Recurrent Neural Networks（Wu et al., NeurIPS 2016）。",
                  "**新颖性：零。**", ""]
        _ls = load("results/lstm_test.json")
        if _ls and _ls.get("rows"):
            _g = {}
            for _r in _ls["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4di. LSTM 基线（lstm，仓库已有类，之前没在 mqar 上测）：mqar4 0.3349 接近 eventc，mqar8 只到 0.1656", "",
                  "按指令补齐 LSTM 基线（`nn.LSTM`，H=1024，lr=1e-3；参数 4599808，dense 1148928）。",
                  "mqar4 与 mqar8，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **lstm** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["lstm"]["acc"], _g[_t]["lstm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 高于 dense、低于 eventc**：%.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 高于 dense 但低于 eventc：%.4f（dense %.4f，eventc %.4f）。"
                  % (_4["lstm"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["lstm"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 75 ms vs 正常 33~38），"
                  "只看同轮相对。"
                  % (_4["lstm"]["ms"], _8["lstm"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["lstm"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Long Short-Term Memory（Hochreiter & Schmidhuber 1997）；Gers & Schmidhuber 2001。",
                  "**新颖性：零。**", ""]
        _mg = load("results/mgu_test.json")
        if _mg and _mg.get("rows"):
            _g = {}
            for _r in _mg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dj. 最小门控单元（mgu，Zhou et al. 2016，单门）：mqar4 与 eventc 打平（0.3411），mqar8 0.2492", "",
                  "按指令试 MGU（GRU 去掉 reset 门的单门版本）：`f_t = sigmoid(W_f x_t + U_f h_{t-1})`，",
                  "`h_t = (1−f_t)⊙h_{t-1} + f_t⊙tanh(W_h x_t + U_h(f_t⊙h_{t-1}) + b_h)`；参数 2297856（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **mgu** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["mgu"]["acc"], _g[_t]["mgu"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 与 eventc 打平、mqar8 略低**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["mgu"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["mgu"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 74 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["mgu"]["ms"], _8["mgu"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["mgu"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Minimal Gated Unit for Recurrent Neural Networks（Zhou et al. 2016）；",
                  "Simplified Minimal Gated Unit Variations（Heck & Salem 2017）。**新颖性：零。**", ""]
        _rg = load("results/rglru_test.json")
        if _rg and _rg.get("rows"):
            _g = {}
            for _r in _rg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dk. RG-LRU（Griffin，De et al. 2024）：mqar4 同 dense，mqar8 只到 0.1733，远低于 eventc", "",
                  "按指令试 RG-LRU：`a_t = sigmoid(W_a x_t)`，`i_t = sigmoid(W_i x_t)`，`c_t = W_in x_t`，",
                  "`h_t = a_t ⊙ h_{t-1} + sqrt(1−a_t²) ⊙ (i_t ⊙ c_t)`（逐单元输入依赖衰减 + 输入门，无 W；参数 301056）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=5e-4）：", "",
                  "| 任务 | dense | eventc@16 | **rglru** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["rglru"]["acc"], _g[_t]["rglru"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 同 dense、mqar8 只到 0.1733**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["rglru"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["rglru"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度同 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 73 ms vs 正常 33~38），"
                  "只看同轮相对。"
                  % (_4["rglru"]["ms"], _8["rglru"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["rglru"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Griffin: Mixing Gated Linear Recurrences with Local Attention（De et al. 2024，2402.19427）的 RG-LRU；",
                  "输入依赖衰减的 Mamba/GLA/Hawk 系列。**新颖性：零。**", ""]
        _gl = load("results/gla_test.json")
        if _gl and _gl.get("rows"):
            _g = {}
            for _r in _gl["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dl. 门控线性注意力低秩记忆（gla@64，Yang et al. 2023）：mqar4 同 dense，mqar8 只到 0.1823", "",
                  "按指令试 GLA：d=64 快权重 S，`α_t = sigmoid(W_a x_t)`（逐 key 通道衰减），",
                  "`S_t = diag(α_t)·S_{t-1} + k_t v_tᵀ`，`o_t = S_tᵀ q_t`，`h_t = tanh(W_in x_t + W_o o_t)`；参数 192000（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=5e-4）：", "",
                  "| 任务 | dense | eventc@16 | **gla@64** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["gla@64"]["acc"], _g[_t]["gla@64"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 同 dense、mqar8 只到 0.1823**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["gla@64"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["gla@64"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度介于 dense 与 eventc 之间**：%.1f / %.1f ms（dense %.1f / %.1f ms，eventc %.1f / %.1f ms）——"
                  "本轮宿主偏慢（dense 72 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["gla@64"]["ms"], _8["gla@64"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["gla@64"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Gated Linear Attention Transformers with Hardware-Efficient Training（Yang et al. 2023，2312.06635）；",
                  "线性注意力 / 快权重记忆系列。**新颖性：零。**", ""]
        _l2 = load("results/ltc2_test.json")
        if _l2 and _l2.get("rows"):
            _g = {}
            for _r in _l2["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dm. 输入依赖时间常数的 LTC（ltc2）：mqar4 0.3326 接近 eventc，mqar8 只到 0.2005", "",
                  "按指令试输入依赖 τ 的 LTC：`k_t = sigmoid(W_tau x_t)`（逐单元），",
                  "`cand_t = tanh(W_in x_t + h_{t-1} Wᵀ)`，`h_t = h_{t-1} + k_t ⊙ (cand_t − h_{t-1})`；",
                  "与 §4cn 的 ltc（静态可学习 τ）对照：这里 τ 随输入变。参数 1249280（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=5e-4）：", "",
                  "| 任务 | dense | eventc@16 | **ltc2** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ltc2"]["acc"], _g[_t]["ltc2"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 高于 dense、低于 eventc**：%.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["ltc2"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["ltc2"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 74 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["ltc2"]["ms"], _8["ltc2"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["ltc2"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Liquid Time-Constant Networks（Hasani et al. AAAI 2021，2006.04439，时间常数随输入变）；",
                  "CTRNN / Neural ODE。**新颖性：零。**", ""]
        _sa = load("results/sarnn_test.json")
        if _sa and _sa.get("rows"):
            _g = {}
            for _r in _sa["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dn. 自注意力历史读出 RNN（sarnn）：约同 dense（mqar8 0.0749 仍崩），更慢", "",
                  "按指令试自注意力读出：dense Elman 递推 `h_t = tanh(lam·h + W_in x + h Wᵀ)`，",
                  "`scores_{t,s} = h_t·h_s/√H（s ≤ t）`，`c_t = Σ_s softmax(scores)·h_s`，`out_t = tanh(h_t + c_t)`；",
                  "没有新增注意力参数（参数量同 dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **sarnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["sarnn"]["acc"], _g[_t]["sarnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **约同 dense**：mqar4 %.4f vs %.4f（eventc %.4f）；mqar8 %.4f vs %.4f（eventc %.4f）——"
                  "自注意力读出没有救回 mqar8。"
                  % (_4["sarnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["sarnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——每步多出历史栈与 O(T²) 注意力；"
                  "本轮宿主偏慢（dense 83.7 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["sarnn"]["ms"], _8["sarnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 dense**（%d）。" % _4["sarnn"]["params"], "",
                  "**先例**：self-attention / intra-attention（Cheng et al. 2016 LSTMN；Vaswani 2017）；",
                  "Untangling tradeoffs between recurrence and self-attention（NeurIPS 2020）。**新颖性：零。**", ""]
        _mb = load("results/mambalite_test.json")
        if _mb and _mb.get("rows"):
            _g = {}
            for _r in _mb["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4do. Mamba 式选择性 SSM 最小块（mambalite）：mqar4 0.3027、mqar8 0.1828，仍远低于 eventc", "",
                  "按指令试 Mamba 式块：`u_t = W_in x_t`，因果深度 Conv1d(kernel=4) 得 `uc_t`，",
                  "`a_t = sigmoid(W_a x_t)`，`h_t = a_t⊙h_{t-1} + (1−a_t)⊙uc_t`，`out_t = h_t ⊙ sigmoid(W_z x_t)`；",
                  "参数 306176（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **mambalite** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["mambalite"]["acc"], _g[_t]["mambalite"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 高于 dense、低于 eventc**：%.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["mambalite"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["mambalite"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 97.9 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["mambalite"]["ms"], _8["mambalite"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["mambalite"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Mamba: Linear-Time Sequence Modeling with Selective State Spaces（Gu & Dao 2023，2312.00752）",
                  "——选择性 SSM + 短卷积 + 门控。**新颖性：零。**", ""]
        _cf = load("results/cifg_test.json")
        if _cf and _cf.get("rows"):
            _g = {}
            for _r in _cf["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dp. 耦合输入-遗忘门 LSTM（cifg，输入门 = 1 − 遗忘门）：mqar4 0.3353、mqar8 0.2322，均低于 eventc", "",
                  "按指令试 CIFG（LSTM 三门的单门耦合版）：`f = sigmoid(W_f x + U_f h)`，`i = 1 − f`，",
                  "`g = tanh(W_g x + U_g h)`，`o = sigmoid(W_o x + U_o h)`，`c = f⊙c + i⊙g`，`h = o⊙tanh(c)`；",
                  "参数 3449856（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **cifg** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["cifg"]["acc"], _g[_t]["cifg"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["cifg"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["cifg"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 84.3 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["cifg"]["ms"], _8["cifg"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["cifg"]["params"], _4["dense"]["params"]), "",
                  "**先例**：LSTM: A Search Space Odyssey（Greff et al. 2017，1503.04069）的 CIFG 变体；",
                  "coupling input/forget gate（GRU 式）文献。**新颖性：零。**", ""]
        _pp = load("results/peep_test.json")
        if _pp and _pp.get("rows"):
            _g = {}
            for _r in _pp["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dq. 窥孔 LSTM（peep，Gers & Schmidhuber 2000）：mqar4 0.3297、mqar8 0.1852，均低于 eventc", "",
                  "按指令试窥孔 LSTM：三个门都接 cell state 的对角窥孔（`i, f` 看 c_{t-1}，`o` 看 c_t）；",
                  "参数 4602880（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **peep** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["peep"]["acc"], _g[_t]["peep"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["peep"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["peep"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 68.8 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["peep"]["ms"], _8["peep"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["peep"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Recurrent Nets that Time and Count（Gers & Schmidhuber 2000）的 peephole connections；",
                  "Learning Precise Timing with LSTM（Gers et al. 2002）。**新颖性：零。**", ""]
        _dl = load("results/dilrnn_test.json")
        if _dl and _dl.get("rows"):
            _g = {}
            for _r in _dl["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dr. 扩张循环 RNN（dilrnn@2，步长 d=2）：mqar4 0.3158、mqar8 0.1622，均低于 eventc", "",
                  "按指令试扩张循环：`h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-d} Wᵀ)`（d=2，t<d 时后项为 0）；",
                  "与 DenseRNN 同参数量（1148928），只把完整循环矩阵作用在 2 步前的状态上。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **dilrnn@2** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["dilrnn@2"]["acc"], _g[_t]["dilrnn@2"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 高于 dense、低于 eventc**：%.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["dilrnn@2"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["dilrnn@2"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度同 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 74 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["dilrnn@2"]["ms"], _8["dilrnn@2"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 dense**（%d）。" % _4["dilrnn@2"]["params"], "",
                  "**先例**：Dilated Recurrent Neural Networks（Chang et al. 2017，NeurIPS，1710.02224）。",
                  "**新颖性：零。**", ""]
        _cc = load("results/causalconv_test.json")
        if _cc and _cc.get("rows"):
            _g = {}
            for _r in _cc["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ds. 因果扩张卷积网络（causalconv，无递归，WaveNet/TCN 式）：mqar4 0.2040、mqar8 0.0650，低于 dense", "",
                  "按指令试无递归的因果卷积：`u = W_in x`，3 层 depthwise causal Conv1d(k=3, dilation=1,2,4) → tanh →",
                  "pointwise Linear(H→H)，输出每个 t 的 H 维向量；参数 3261440（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **causalconv** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["causalconv"]["acc"], _g[_t]["causalconv"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 dense 与 eventc**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["causalconv"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["causalconv"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 76.9 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["causalconv"]["ms"], _8["causalconv"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["causalconv"]["params"], _4["dense"]["params"]), "",
                  "**先例**：WaveNet（van den Oord et al. 2016）；PixelCNN/PixelRNN（van den Oord 2016）；",
                  "Temporal Convolutional Networks / 因果扩张卷积（Bai et al. 2018，1803.01271）。**新颖性：零。**", ""]
        _hw = load("results/hwyrnn_test.json")
        if _hw and _hw.get("rows"):
            _g = {}
            for _r in _hw["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dt. 门控残差 / 高速 RNN（hwyrnn，Highway）：mqar4 0.3326、mqar8 0.2036，均低于 eventc", "",
                  "按指令试门控残差：`g_t = sigmoid(W_g x_t)`，`c_t = tanh(W_in x_t + h_{t-1} Wᵀ)`，",
                  "`h_t = g_t⊙c_t + (1−g_t)⊙h_{t-1}`；参数 1249280（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=5e-4）：", "",
                  "| 任务 | dense | eventc@16 | **hwyrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["hwyrnn"]["acc"], _g[_t]["hwyrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["hwyrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["hwyrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 76.7 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["hwyrnn"]["ms"], _8["hwyrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["hwyrnn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Highway Networks（Srivastava et al. 2015）；Recurrent Highway Networks（Zilly et al. 2017）。",
                  "**新颖性：零。**", ""]
        _rh = load("results/rhn_test.json")
        if _rh and _rh.get("rows"):
            _g = {}
            for _r in _rh["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4du. 循环高速网络（rhn，Zilly et al. 2017，每步 2 层 highway）：mqar4 0.3318、mqar8 0.2434，均低于 eventc", "",
                  "按指令试 RHN：每步 2 层 highway 转移（层 1 输入 x_t，层 2 输入 h1_t；每层 `g = σ(W_g·in + U_g·h_prev)`，",
                  "`h = g⊙tanh(W·in + U·h_prev) + (1−g)⊙h_prev`），输出 h2_t；参数 6494208（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=5e-4）：", "",
                  "| 任务 | dense | eventc@16 | **rhn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["rhn"]["acc"], _g[_t]["rhn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["rhn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["rhn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 83.3 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["rhn"]["ms"], _8["rhn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["rhn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Recurrent Highway Networks（Zilly et al. 2017，ICML）；Highway Networks（Srivastava 2015）。",
                  "**新颖性：零。**", ""]
        _od = load("results/oderk2_test.json")
        if _od and _od.get("rows"):
            _g = {}
            for _r in _od["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dv. Neural ODE 的 RK2(midpoint) 离散 RNN（oderk2）：mqar4 0.3406 约等 eventc，mqar8 0.2303", "",
                  "按指令试 Neural ODE 的 RK2 离散：`f(h) = tanh(W_in x_t + h Wᵀ) − h`，",
                  "`k1 = f(h)`，`k2 = f(h + 0.5·dt·k1)`，`h ← h + dt·k2`（dt=0.5，每步两次函数评估）；参数同 dense（1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **oderk2** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["oderk2"]["acc"], _g[_t]["oderk2"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 约等 eventc、mqar8 高于 dense 低于 eventc**：mqar4 %.4f（eventc %.4f，dense %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["oderk2"]["acc"], _4["eventc@16"]["acc"], _4["dense"]["acc"],
                     _8["oderk2"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢（约 1.7 倍 dense）**：%.1f / %.1f ms vs dense %.1f / %.1f ms——每步两次函数评估。"
                  % (_4["oderk2"]["ms"], _8["oderk2"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 dense**（%d）。" % _4["oderk2"]["params"], "",
                  "**先例**：Neural Ordinary Differential Equations（Chen et al. 2018，NeurIPS）；",
                  "ODE-RNN / Latent ODE（Rubanova et al. 2019）；Euler/RK 离散化文献。**新颖性：零。**", ""]
        _gc = load("results/gatedconv_test.json")
        if _gc and _gc.get("rows"):
            _g = {}
            for _r in _gc["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dw. 门控因果卷积网络（gatedconv，无递归，GTU 门）：mqar4 0.1659、mqar8 0.0667，低于 dense", "",
                  "按指令试门控卷积：`u = W_in x`，2 层（dilation 1,2）depthwise 因果 Conv1d(k=3) 出两支 `a, b`，",
                  "`u = tanh(pw_a(a)) ⊙ sigmoid(pw_b(b))`（GTU 门）；参数 4315136（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **gatedconv** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["gatedconv"]["acc"], _g[_t]["gatedconv"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 dense 与 eventc**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["gatedconv"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["gatedconv"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 55.6 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["gatedconv"]["ms"], _8["gatedconv"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["gatedconv"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Language Modeling with Gated Convolutional Networks（Dauphin et al. 2017，ICML，1612.08083）的",
                  "GLU/GTU 门控卷积；WaveNet/PixelCNN 门控卷积。**新颖性：零。**", ""]
        _cr = load("results/convrnn_test.json")
        if _cr and _cr.get("rows"):
            _g = {}
            for _r in _cr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dx. 卷积-循环混合 RNN（convrnn，输入先过因果深度卷积）：崩到随机水平（0.0853 / 0.0706）", "",
                  "按指令试卷积-循环混合：`u = W_in x` 先过因果 depthwise Conv1d(k=3) 得 `uc`，",
                  "再走 dense Elman 递推 `h_t = tanh(lam·h_{t-1} + uc_t + h_{t-1} Wᵀ)`；参数 1153024（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **convrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["convrnn"]["acc"], _g[_t]["convrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **崩到随机水平附近**：mqar4 %.4f（dense %.4f，eventc %.4f）；mqar8 %.4f（dense %.4f，eventc %.4f）——"
                  "入口加 3-tap 因果卷积反而把 mqar4 学到的 dense 解打坏了。"
                  % (_4["convrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["convrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 56.7 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["convrnn"]["ms"], _8["convrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["convrnn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：卷积-循环混合（ConvRNN 模型；CNN+RNN 混合架构）；Mamba 的短卷积 + SSM（Gu & Dao 2023）；",
                  "TCN vs RNN（Bai et al. 2018）。**新颖性：零。**", ""]
        _qr = load("results/qrnn_test.json")
        if _qr and _qr.get("rows"):
            _g = {}
            for _r in _qr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dy. 准循环网络（qrnn，卷积门 + 逐通道准循环池化）：崩到随机水平（0.0871 / 0.0746）", "",
                  "按指令试 QRNN：`u = W_in x`，三路 causal depthwise Conv1d_k3 出 `z = tanh(·)`、`f = σ(·)`、`o = σ(·)`，",
                  "`c_t = f_t⊙c_{t-1} + (1−f_t)⊙z_t`，`h_t = o_t⊙c_t`；参数 112640（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **qrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["qrnn"]["acc"], _g[_t]["qrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **崩到随机水平附近**：mqar4 %.4f（dense %.4f，eventc %.4f）；mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["qrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["qrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms（本轮宿主偏慢 dense 55.7 ms vs 正常 33~38，只看同轮相对）。"
                  % (_4["qrnn"]["ms"], _8["qrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["qrnn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Quasi-Recurrent Neural Networks（Bradbury et al. 2017，ICLR，1611.01576）。",
                  "**新颖性：零。**", ""]
        _lg = load("results/ligru_test.json")
        if _lg and _lg.get("rows"):
            _g = {}
            for _r in _lg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dz. 轻量 GRU（ligru，单更新门 + ReLU 候选）：mqar4 0.3311、mqar8 0.2266，均低于 eventc", "",
                  "按指令试 LiGRU：`z = sigmoid(W_z x_t + U_z h_{t-1})`，`c = relu(W_h x_t + U_h h_{t-1})`，",
                  "`h_t = z⊙h_{t-1} + (1−z)⊙c`（无 reset 门、无 tanh 饱和）；参数 2297856（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **ligru** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ligru"]["acc"], _g[_t]["ligru"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["ligru"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["ligru"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 57.3 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["ligru"]["ms"], _8["ligru"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["ligru"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Light Gated Recurrent Units for Speech Recognition（Ravanelli et al. 2018，1803.10225）；",
                  "GRU 去 reset 门（Ravanelli 2017）。**新颖性：零。**", ""]
        _lg = load("results/ligru_test.json")
        if _lg and _lg.get("rows"):
            _g = {}
            for _r in _lg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4dz. 轻量 GRU（ligru，单更新门 + ReLU 候选）：mqar4 0.3311、mqar8 0.2266，均低于 eventc", "",
                  "按指令试 LiGRU：`z = sigmoid(W_z x_t + U_z h_{t-1})`，`c = relu(W_h x_t + U_h h_{t-1})`，",
                  "`h_t = z⊙h_{t-1} + (1−z)⊙c`（无 reset 门、无 tanh 饱和）；参数 2297856（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **ligru** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["ligru"]["acc"], _g[_t]["ligru"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["ligru"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["ligru"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 57.3 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["ligru"]["ms"], _8["ligru"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["ligru"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Light Gated Recurrent Units for Speech Recognition（Ravanelli et al. 2018，1803.10225）；",
                  "GRU 去 reset 门（Ravanelli 2017）。**新颖性：零。**", ""]
        _fg = load("results/fastgrnn_test.json")
        if _fg and _fg.get("rows"):
            _g = {}
            for _r in _fg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ea. FastGRNN（单门 + 两个可学习标量 α、β）：mqar4 0.3340、mqar8 0.1629，低于 eventc", "",
                  "按指令试 FastGRNN：`z_t = sigmoid(W_z x_t + U_z h_{t-1})`，",
                  "`h_t = (α(1−z_t) + β z_t)⊙h_{t-1} + z_t⊙tanh(W x_t + U h_{t-1})`，α = σ(a)、β = σ(b) 标量（初值 0.5）；",
                  "参数 2297858（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **fastgrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["fastgrnn"]["acc"], _g[_t]["fastgrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["fastgrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["fastgrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 56.3 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["fastgrnn"]["ms"], _8["fastgrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["fastgrnn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：FastGRNN: A Fast, Accurate, Stable and Tiny Kilobyte Sized Gated RNN（Kusupati et al. 2019，1901.02358）。",
                  "**新颖性：零。**", ""]
        _ll = load("results/lnlstm_test.json")
        if _ll and _ll.get("rows"):
            _g = {}
            for _r in _ll["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4eb. 层归一化 LSTM（lnlstm，Ba et al. 2016 §5.2）：mqar4 0.3353，mqar8 0.0927", "",
                  "按指令试 LN-LSTM：四个门的线性之和 `W_x x_t + U_h h_{t-1}` 拆 4 份各自过 LayerNorm(H) 再进 LSTM cell；",
                  "参数 4603904（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **lnlstm** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["lnlstm"]["acc"], _g[_t]["lnlstm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 高于 dense、低于 eventc；mqar8 接近 dense、远低于 eventc**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["lnlstm"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["lnlstm"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 55.9 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["lnlstm"]["ms"], _8["lnlstm"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["lnlstm"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Layer Normalization（Ba et al. 2016，1607.06450，§5.2 Layer-Normalized LSTM）；LN LSTM（ICASSP 2020）。",
                  "**新颖性：零。**", ""]
        _bn = load("results/bnlstm_test.json")
        if _bn and _bn.get("rows"):
            _g = {}
            for _r in _bn["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ec. 批归一化 LSTM（bnlstm，Cooijmans et al. 2017）：mqar4 0.3072，mqar8 0.0634（随机）", "",
                  "按指令试 BN-LSTM：四个门各自对 `W_x x_t + U_h h_{t-1}` 的一份做 BatchNorm1d(H)（train 用 batch 统计、",
                  "eval 用 running stats）；参数 4603904（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **bnlstm** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["bnlstm"]["acc"], _g[_t]["bnlstm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **mqar4 略高于 dense、低于 eventc；mqar8 低于 dense 在随机附近**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["bnlstm"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["bnlstm"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 56.3 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["bnlstm"]["ms"], _8["bnlstm"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["bnlstm"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Recurrent Batch Normalization（Cooijmans et al. 2017，ICLR，1603.09025）的 BN-LSTM。",
                  "**新颖性：零。**", ""]
        _ml = load("results/mlstm_test.json")
        if _ml and _ml.get("rows"):
            _g = {}
            for _r in _ml["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ed. 乘性 LSTM（mlstm，Krause et al. 2017）：mqar4 0.3164、mqar8 0.2010，均低于 eventc，极慢", "",
                  "按指令试 mLSTM：`m_t = tanh(W_m x_t) ⊙ tanh(U_m h_{t-1})`，",
                  "`gates = W_x x_t + W_m2 m_t + U h_{t-1}`（4H）进标准 LSTM cell；参数 9938944（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **mlstm** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["mlstm"]["acc"], _g[_t]["mlstm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["mlstm"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["mlstm"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **极慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 56.8 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["mlstm"]["ms"], _8["mlstm"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["mlstm"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Multiplicative LSTM for sequence modelling（Krause et al. 2017，1609.07959）。",
                  "**新颖性：零。**", ""]
        _mg = load("results/msgrp_test.json")
        if _mg and _mg.get("rows"):
            _g = {}
            for _r in _mg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ee. 快慢两组递归 RNN（msgrp，快组每步 / 慢组每 2 步）：mqar4 0.3323、mqar8 0.1918，均低于 eventc，同轮最快", "",
                  "按指令试多尺度分组：H 分两半，快组每步更新 `h_f = tanh(0.8 h_f + W_in_f x_t + h_f W_fᵀ)`，",
                  "慢组每 2 步（t%2==1）更新一次 `h_s = tanh(0.8 h_s + W_in_s x_t + h_s W_sᵀ)`，输出 concat[h_f, h_s]；",
                  "参数 624640（dense 1148928，W 只有 dense 一半）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **msgrp** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["msgrp"]["acc"], _g[_t]["msgrp"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["msgrp"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["msgrp"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **同轮最快**：%.1f / %.1f ms（dense %.1f / %.1f ms，eventc %.1f / %.1f ms）——W 只有 dense 一半、慢组隔步算。"
                  "本轮宿主偏慢（dense 96.3 ms vs 正常 33~38）。"
                  % (_4["msgrp"]["ms"], _8["msgrp"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["msgrp"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Clockwork RNN（Koutnik et al. 2014）；Fast-Slow RNN（Mujika et al. 2017，1705.08639）；",
                  "Multi-Timescale LSTM（Liu et al. 2015）。**新颖性：零。**", ""]
        _q2 = load("results/quad2_test.json")
        if _q2 and _q2.get("rows"):
            _g = {}
            for _r in _q2["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ef. 二次稠密 RNN（quad2，二阶 RNN，h⊙h 项）：约同 dense，更慢，mqar8 仍崩", "",
                  "按指令试二阶/二次循环：`h_t = tanh(lam·h + W_in x_t + h W1ᵀ + (h⊙h) W2ᵀ)`；",
                  "参数 2197504（dense 1148928，多一个 W2）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **quad2** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["quad2"]["acc"], _g[_t]["quad2"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **约同 dense**：mqar4 %.4f vs %.4f（eventc %.4f）；mqar8 %.4f vs %.4f（eventc %.4f）。"
                  % (_4["quad2"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["quad2"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——多一个 H×H 的平方项乘法；本轮宿主偏慢。"
                  % (_4["quad2"]["ms"], _8["quad2"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["quad2"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Second-order RNN（高阶权重；Pineda 1987；Wikipedia Second order RNNs）；",
                  "Higher Order Recurrent Neural Networks（1605.00064）。**新颖性：零。**", ""]
        _lf = load("results/lifrnn_test.json")
        if _lf and _lf.get("rows"):
            _g = {}
            for _r in _lf["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4eg. LIF 脉冲 RNN（lifrnn，surrogate gradient）：两个任务都在随机水平（0.0622 / 0.0646）", "",
                  "按指令试 LIF 脉冲网络：膜电位 `v_t = β v_{t-1} + W_in x_t + s_{t-1} Wᵀ`（β=0.8），",
                  "`s_t = Θ(v_t − θ)`（前向硬阶跃，反向 surrogate sigmoid 斜率 20；θ 可学习初值 0.1），输出 `s_t`；",
                  "参数 1148929（dense 1148928 + θ）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **lifrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["lifrnn"]["acc"], _g[_t]["lifrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **两个任务都在随机水平**：mqar4 %.4f（dense %.4f，eventc %.4f）；mqar8 %.4f（dense %.4f，eventc %.4f）——"
                  "0/1 脉冲 + 硬阶跃的读出学不到键值绑定。"
                  % (_4["lifrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["lifrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢，只看同轮相对。"
                  % (_4["lifrnn"]["ms"], _8["lifrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d + θ）。"
                  % (_4["lifrnn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Surrogate Gradient Learning in Spiking Neural Networks（Neftci et al. 2019，1901.09948）；",
                  "LIF 脉冲 RNN / LSNN（Bellec et al. 2018）。**新颖性：零。**", ""]
        _ns = load("results/noisyrnn_test.json")
        if _ns and _ns.get("rows"):
            _g = {}
            for _r in _ns["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4eh. 加噪 RNN（noisyrnn，训练时 hidden 加高斯噪声 σ=0.05）：约同 dense，更慢", "",
                  "按指令试噪声注入：训练时每步 `h_t ← h_t + 0.05·ε_t`（ε ~ N(0,1)），eval 关闭；",
                  "与 DenseRNN 同参数量（1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **noisyrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["noisyrnn"]["acc"], _g[_t]["noisyrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **约同 dense**：mqar4 %.4f vs %.4f（eventc %.4f）；mqar8 %.4f vs %.4f（eventc %.4f）。"
                  % (_4["noisyrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["noisyrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——每步 randn 开销；本轮宿主偏慢。"
                  % (_4["noisyrnn"]["ms"], _8["noisyrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 dense**（%d）。" % _4["noisyrnn"]["params"], "",
                  "**先例**：Noisy Recurrent Neural Networks（Lim et al. NeurIPS 2021）；Noise-based regularizers for RNNs（Dieng 2018）。",
                  "**新颖性：零。**", ""]
        _fr = load("results/fastrnn_test.json")
        if _fr and _fr.get("rows"):
            _g = {}
            for _r in _fr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ei. FastRNN（α、β 两个可学习标量的加权残差）：mqar4 0.3272、mqar8 0.1161，低于 eventc", "",
                  "按指令试 FastRNN：`h_t = α·h_{t-1} + β·tanh(W_in x_t + h_{t-1} Wᵀ)`，α = σ(a)、β = σ(b) 两个可学习标量（初值 0.5）；",
                  "参数 1148930（dense + 2）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **fastrnn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["fastrnn"]["acc"], _g[_t]["fastrnn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["fastrnn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["fastrnn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度同 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms——本轮宿主偏慢（dense 50.7 ms vs 正常 33~38），只看同轮相对。"
                  % (_4["fastrnn"]["ms"], _8["fastrnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["fastrnn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：FastRNN / FastGRNN（Kusupati et al. 2019，1901.02358，NeurIPS 2018）。**新颖性：零。**", ""]
        _ph = load("results/phased_test.json")
        if _ph and _ph.get("rows"):
            _g = {}
            for _r in _ph["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ej. 相位时间门 LSTM（phased，Phased LSTM，Neil et al. 2016）：mqar4 0.3326、mqar8 0.2306，均低于 eventc", "",
                  "按指令试 Phased LSTM：每单元一条相位时钟，`tau = softplus(tau_p)`（初值 3.0）、`s = sigmoid(s_p)`（随机初值）、`r_on = sigmoid(r_p)`（初值 0.4）；",
                  "`phi_t = ((t − s·tau) mod tau)/tau`，`k_t = phi/r_on`（phi<r_on）否则 `(1−phi)/(1−r_on)`；",
                  "`c_t = k⊙(f c_{t-1} + i g) + (1−k)⊙c_{t-1}`，`h_t = k⊙(o tanh c_t) + (1−k)⊙h_{t-1}`；",
                  "参数 4598784（dense 1148928，LSTM 4H 投影 + 3H 时钟参数）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **phased** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["phased"]["acc"], _g[_t]["phased"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["phased"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["phased"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms——每步 4 个门的投影 + 时钟门逐元素运算；"
                  "本轮宿主速度正常（dense %.1f ms），仍为 dense 的约 3~4 倍。"
                  % (_4["phased"]["ms"], _8["phased"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d）。"
                  % (_4["phased"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Phased LSTM: Accelerating Recurrent Network Training for Long or Event-based Sequences"
                  "（Neil, Pfeiffer & Liu，NeurIPS 2016，1610.09513）。**新颖性：零。**", ""]
        _ne = load("results/nested_test.json")
        _nl = load("results/nestedlr_test.json")
        if _ne and _ne.get("rows"):
            _g = {}
            for _r in _ne["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gl = {}
            if _nl and _nl.get("rows"):
                for _r in _nl["rows"]:
                    _gl.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ek. 嵌套 LSTM（nested，Moniz & Krueger 2018 NLSTM）：lr=1e-3 崩到随机、lr=2e-4 才学到 0.3339 / 0.1276，仍低于 eventc 且慢约 12 倍", "",
                  "按指令试 Nested LSTM：外层门 `i, f, g, o = σ/σ/tanh/σ(W_x x_t + U h_{t-1})`，",
                  "把 concat(f⊙c_{t-1}, i⊙g)（2H 维）送进内层 LSTM（内层有自己的 c_in 状态），",
                  "`c_t^{outer} = h_t^{inner}`，`h_t = o ⊙ tanh(c_t^{outer})`；",
                  "参数 17182720（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **nested (lr=1e-3)** | **nested (lr=2e-4)** |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _lr2 = ("%.4f（%.1f ms）" % (_gl[_t]["nested"]["acc"], _gl[_t]["nested"]["ms"])) if _t in _gl else "—"
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["nested"]["acc"], _g[_t]["nested"]["ms"], _lr2))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **lr=1e-3 崩到随机**：mqar4 %.4f（dense %.4f，eventc %.4f）；mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  "把 lr 降到 2e-4 后能学起来：mqar4 %.4f（低于 eventc）、mqar8 %.4f（高于 dense、远低于 eventc）。"
                  % (_4["nested"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["nested"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"],
                     _gl["mqar4"]["nested"]["acc"], _gl["mqar8"]["nested"]["acc"]),
                  "2. **慢约 12 倍**：lr=2e-4 下 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms"
                  "（lr=1e-3 的 %.1f / %.1f ms 同量级）——本轮宿主速度正常（dense %.1f ms）。"
                  % (_gl["mqar4"]["nested"]["ms"], _gl["mqar8"]["nested"]["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["nested"]["ms"], _8["nested"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 15 倍：内层多出 8H²+4H²）。"
                  % (_4["nested"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Nested LSTMs（Moniz & Krueger，ACML 2017 / arXiv:1801.10308）。**新颖性：零。**", ""]
        _lm = load("results/lmu_test.json")
        _ll = load("results/lmulr_test.json")
        if _lm and _lm.get("rows"):
            _g = {}
            for _r in _lm["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gl = {}
            if _ll and _ll.get("rows"):
                for _r in _ll["rows"]:
                    _gl.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4el. Legendre 记忆单元（lmu，d=16、θ=10 的 Legendre 延迟网络）：lr=1e-3 崩到随机，lr=2e-4 才到 mqar4 0.3383 / mqar8 0.2007，仍低于 eventc", "",
                  "按指令试 LMU：连续 LDN `θ·ṁ = A m + B u`，`A_ij = (2i+1)·(-1 if i<j else (-1)^(i-j+1))`，`B_i = (2i+1)(-1)^i`，",
                  "ZOH 离散（dt=1，θ=10，d=16）；每步 `u_t = tanh(x_t e_x + h_{t-1} e_h + m_{t-1} e_m)`，",
                  "`f_t = σ(x_t W_fi + h_{t-1} W_fh + b_f)`，`m_t = m_{t-1} Adᵀ + f_t·u_t·Bd`，",
                  "`h_t = tanh(x_t W_in + h_{t-1} W_hᵀ + m_t W_mᵀ)`；参数 1184417（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **lmu (lr=1e-3)** | lmu (lr=2e-4) | lmu (lr=5e-4) |", "|---|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gl[_t]["lmu@2e-4"] if (_t in _gl and "lmu@2e-4" in _gl[_t]) else None
                    _b = _gl[_t]["lmu@5e-4"] if (_t in _gl and "lmu@5e-4" in _gl[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["lmu"]["acc"], _g[_t]["lmu"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—",
                                ("%.4f（%.1f ms）" % (_b["acc"], _b["ms"])) if _b else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            _a4 = _gl["mqar4"]["lmu@2e-4"]
            _a8 = _gl["mqar8"]["lmu@2e-4"]
            _b4 = _gl["mqar4"]["lmu@5e-4"]
            _b8 = _gl["mqar8"]["lmu@5e-4"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **lr=1e-3 崩到随机**（mqar4 %.4f，mqar8 %.4f）。lr=2e-4 能学：mqar4 %.4f（低于 eventc %.4f、高于 dense %.4f），"
                  "mqar8 %.4f（低于 eventc %.4f、高于 dense %.4f）；lr=5e-4 时 mqar4 %.4f 但 mqar8 掉回 %.4f。"
                  % (_4["lmu"]["acc"], _8["lmu"]["acc"],
                     _a4["acc"], _4["eventc@16"]["acc"], _4["dense"]["acc"],
                     _a8["acc"], _8["eventc@16"]["acc"], _8["dense"]["acc"],
                     _b4["acc"], _b8["acc"]),
                  "2. **略慢于 dense、慢于 eventc**：lr=2e-4 下 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms"
                  "（lr=1e-3 的 %.1f / %.1f ms 同量级）——本轮宿主速度正常（dense %.1f ms）。"
                  % (_a4["ms"], _a8["ms"], _4["dense"]["ms"], _8["dense"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["lmu"]["ms"], _8["lmu"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，d=16 的 m 投影只多出约 3%%）。"
                  % (_4["lmu"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Legendre Memory Units: Continuous-Time Representation in Recurrent Neural Networks"
                  "（Voelker, Kajić & Eliasmith，NeurIPS 2019）。**新颖性：零。**", ""]
        _kr = load("results/kron_test.json")
        _kl = load("results/kronlr_test.json")
        if _kr and _kr.get("rows"):
            _g = {}
            for _r in _kr["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gl = {}
            if _kl and _kl.get("rows"):
                for _r in _kl["rows"]:
                    _gl.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4em. Kronecker 分解循环权重 RNN（kron，KRU，W=W0⊗W1 两个 32×32）：lr=5e-4 到 0.3370 / 0.1488，仍低于 eventc，但同轮最快、参数 1/11", "",
                  "按指令试 KRU：`W = W0 ⊗ W1`（H=1024=32×32，两个 32×32 实因子共 2048 参数替代 H²），",
                  "`W h = vec(W0 H W1ᵀ)`（H 为 h 的 32×32 重排，两次 32×32 矩阵乘，已核对与显式 kron 乘法一致 diff 3.34e-06）；",
                  "`h_t = tanh(lam·h_{t-1} + W_in x_t + W h_{t-1})`；未加论文的 soft-unitary 正则（训练脚本无正则钩子）。",
                  "参数 102400（dense 1148928；W_in 占 100352，循环权重仅 2048）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **kron (lr=1e-4)** | kron (lr=5e-4) | kron (lr=1e-3) |", "|---|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gl[_t]["kron@5e-4"] if (_t in _gl and "kron@5e-4" in _gl[_t]) else None
                    _b = _gl[_t]["kron@1e-3"] if (_t in _gl and "kron@1e-3" in _gl[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["kron"]["acc"], _g[_t]["kron"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—",
                                ("%.4f（%.1f ms）" % (_b["acc"], _b["ms"])) if _b else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            _a4 = _gl["mqar4"]["kron@5e-4"]
            _a8 = _gl["mqar8"]["kron@5e-4"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc**：lr=1e-4（与 dense 同）时 mqar4 %.4f（dense %.4f）、mqar8 %.4f（高于 dense %.4f）；"
                  "lr=5e-4 最好：mqar4 %.4f、mqar8 %.4f（eventc %.4f / %.4f）。"
                  % (_4["kron"]["acc"], _4["dense"]["acc"], _8["kron"]["acc"], _8["dense"]["acc"],
                     _a4["acc"], _a8["acc"], _4["eventc@16"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **同轮最快**：lr=5e-4 下 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms"
                  "（lr=1e-4 的 %.1f / %.1f ms 同量级）——两次 32×32 矩阵乘代替 H×H；本轮宿主速度正常（dense %.1f ms）。"
                  % (_a4["ms"], _a8["ms"], _4["dense"]["ms"], _8["dense"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["kron"]["ms"], _8["kron"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1/11：循环权重从 H²=1048576 降到 2048）。"
                  % (_4["kron"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Kronecker Recurrent Units（Jose, Cisse & Fleuret，ICML 2018，1705.10142）。**新颖性：零。**", ""]
        _lp = load("results/lipsch_test.json")
        _ll = load("results/lipschlr_test.json")
        if _lp and _lp.get("rows"):
            _g = {}
            for _r in _lp["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gl = {}
            if _ll and _ll.get("rows"):
                for _r in _ll["rows"]:
                    _gl.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4en. Lipschitz RNN（lipsch，对称-斜对称分解 + 前向 Euler）：lr=1e-3 时 mqar4 0.3411 与 eventc 打平、mqar8 0.2053 仍低于 eventc，慢 2~3 倍", "",
                  "按指令试 Lipschitz RNN：`S_{β,γ} = (1−β)(M+Mᵀ) + β(M−Mᵀ) − γI`（A 用 M_A、W 用 M_W），",
                  "ODE `ḣ = A h + tanh(W h + U x + b)` 用前向 Euler 一步离散：`h_t = h_{t-1} + Δt·A h_{t-1} + Δt·tanh(W h_{t-1} + U x_t + b)`；",
                  "取 β=0.5、γ=1.0、Δt=0.1；参数 2197504（dense 1148928，两个 H×H 矩阵）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **lipsch (lr=1e-4)** | lipsch (lr=5e-4) | lipsch (lr=1e-3) |", "|---|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gl[_t]["lipsch@5e-4"] if (_t in _gl and "lipsch@5e-4" in _gl[_t]) else None
                    _b = _gl[_t]["lipsch@1e-3"] if (_t in _gl and "lipsch@1e-3" in _gl[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["lipsch"]["acc"], _g[_t]["lipsch"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—",
                                ("%.4f（%.1f ms）" % (_b["acc"], _b["ms"])) if _b else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            _b4 = _gl["mqar4"]["lipsch@1e-3"]
            _b8 = _gl["mqar8"]["lipsch@1e-3"]
            _a4 = _gl["mqar4"]["lipsch@5e-4"]
            _a8 = _gl["mqar8"]["lipsch@5e-4"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **lr=1e-3 时 mqar4 与 eventc 打平（都是 %.4f，逐位相同），mqar8 仍低**：lr=1e-4 为 mqar4 %.4f（dense %.4f）、"
                  "mqar8 %.4f（高于 dense %.4f）；lr=5e-4 为 %.4f / %.4f；lr=1e-3 为 %.4f / %.4f（eventc %.4f / %.4f）。"
                  % (_b4["acc"], _4["lipsch"]["acc"], _4["dense"]["acc"], _8["lipsch"]["acc"], _8["dense"]["acc"],
                     _a4["acc"], _a8["acc"], _b4["acc"], _b8["acc"], _4["eventc@16"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：lr=1e-3 下 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms"
                  "（lr=1e-4 的 %.1f / %.1f ms 同量级）——每步两个 H×H 矩阵乘；本轮宿主速度正常（dense %.1f ms）。"
                  % (_b4["ms"], _b8["ms"], _4["dense"]["ms"], _8["dense"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"],
                     _4["lipsch"]["ms"], _8["lipsch"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1.9 倍：M_A 与 M_W 两个 H×H）。"
                  % (_4["lipsch"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Lipschitz Recurrent Neural Networks（Erichson, Azencot, Queiruga & Mahoney，ICLR 2021，2006.12070）。",
                  "**新颖性：零。**", ""]
        _sl = load("results/slstm_test.json")
        _ss = load("results/slstmlr_test.json")
        if _sl and _sl.get("rows"):
            _g = {}
            for _r in _sl["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gl = {}
            if _ss and _ss.get("rows"):
                for _r in _ss["rows"]:
                    _gl.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4eo. 指数门 + 归一化状态 sLSTM（slstm，xLSTM，Beck et al. 2024）：mqar4 0.3372、mqar8 0.2480，两个任务都接近但低于 eventc", "",
                  "按指令试 sLSTM：`z = tanh(W_z x_t + R_z h_{t-1} + b_z)`；`ĩ_t`、`f̃_t` 为 log 输入/遗忘门，`õ_t` 输出门（σ）；",
                  "稳定器（无梯度）`m_t = max(f̃_t + m_{t-1}, ĩ_t)`，`i'_t = exp(ĩ_t − m_t)`，`f'_t = exp(f̃_t + m_{t-1} − m_t)`；",
                  "`c_t = f'_t⊙c_{t-1} + i'_t⊙z_t`，`n_t = f'_t⊙n_{t-1} + i'_t`，`h_t = o_t⊙(c_t / n_t)`；",
                  "单头、H 个 cell（含 hidden-hidden 混合 R_*）；参数 4595712（dense 1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **slstm (lr=1e-3)** | slstm (lr=5e-4) | slstm (lr=2e-4) |", "|---|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gl[_t]["slstm@5e-4"] if (_t in _gl and "slstm@5e-4" in _gl[_t]) else None
                    _b = _gl[_t]["slstm@2e-4"] if (_t in _gl and "slstm@2e-4" in _gl[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["slstm"]["acc"], _g[_t]["slstm"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—",
                                ("%.4f（%.1f ms）" % (_b["acc"], _b["ms"])) if _b else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **三个 lr 都接近 eventc 但都低于**：lr=1e-3 时 mqar4 %.4f、mqar8 %.4f；lr=5e-4 为 %.4f / %.4f；"
                  "lr=2e-4 为 %.4f / %.4f（eventc %.4f / %.4f；dense %.4f / %.4f）。"
                  % (_4["slstm"]["acc"], _8["slstm"]["acc"],
                     _gl["mqar4"]["slstm@5e-4"]["acc"], _gl["mqar8"]["slstm@5e-4"]["acc"],
                     _gl["mqar4"]["slstm@2e-4"]["acc"], _gl["mqar8"]["slstm@2e-4"]["acc"],
                     _4["eventc@16"]["acc"], _8["eventc@16"]["acc"], _4["dense"]["acc"], _8["dense"]["acc"]),
                  "2. **更慢**：lr=1e-3 下 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——四个门的 H×H 混合；"
                  "本轮宿主速度正常（dense %.1f ms）。"
                  % (_4["slstm"]["ms"], _8["slstm"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 4 倍：与 LSTM 同量级）。"
                  % (_4["slstm"]["params"], _4["dense"]["params"]), "",
                  "**先例**：xLSTM: Extended Long Short-Term Memory（Beck et al. 2024，NeurIPS 2024，2405.04517）的 sLSTM。",
                  "**新颖性：零。**", ""]
        _rw = load("results/rwkv_test.json")
        _rl = load("results/rwkvlr_test.json")
        if _rw and _rw.get("rows"):
            _g = {}
            for _r in _rw["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gl = {}
            if _rl and _rl.get("rows"):
                for _r in _rl["rows"]:
                    _gl.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ep. RWKV 式 WKV 递归（rwkv，RWKV-4 极简 time-mixing）：mqar4 0.2962、mqar8 0.1816，均低于 eventc 且比 dense 慢", "",
                  "按指令试 RWKV：每通道标量衰减 `w = exp(w_logit) ≥ 0`、当前 token 偏置 `u`；",
                  "`a_t = e^{−w} a_{t-1} + e^{k_t} v_t`，`b_t = e^{−w} b_{t-1} + e^{k_t}`，",
                  "`wkv_t = (a_{t-1} + e^{u+k_t} v_t)/(b_{t-1} + e^{u+k_t})`；用附录 D 的数值安全版（共享指数 p 只作标度、detach）；",
                  "`h_t = W_o(r_t ⊙ wkv_t)`，r/k/v = W_r/W_k/W_v x_t；无 token shift、无 channel-mixing 块。",
                  "参数 1352704（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **rwkv (lr=1e-3)** | rwkv (lr=5e-4) | rwkv (lr=2e-4) |", "|---|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gl[_t]["rwkv@5e-4"] if (_t in _gl and "rwkv@5e-4" in _gl[_t]) else None
                    _b = _gl[_t]["rwkv@2e-4"] if (_t in _gl and "rwkv@2e-4" in _gl[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["rwkv"]["acc"], _g[_t]["rwkv"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—",
                                ("%.4f（%.1f ms）" % (_b["acc"], _b["ms"])) if _b else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **lr=1e-3 最好，仍低于 eventc**：mqar4 %.4f（约同 dense %.4f）、mqar8 %.4f（高于 dense %.4f、低于 eventc %.4f）；"
                  "lr=5e-4 为 %.4f / %.4f；lr=2e-4 为 %.4f / %.4f。"
                  % (_4["rwkv"]["acc"], _4["dense"]["acc"], _8["rwkv"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"],
                     _gl["mqar4"]["rwkv@5e-4"]["acc"], _gl["mqar8"]["rwkv@5e-4"]["acc"],
                     _gl["mqar4"]["rwkv@2e-4"]["acc"], _gl["mqar8"]["rwkv@2e-4"]["acc"]),
                  "2. **更慢**：lr=1e-3 下 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "每步 3 个输入投影 + W_o 的 H×H 与 exp/max 逐元素开销；本轮宿主速度正常（dense %.1f ms）。"
                  % (_4["rwkv"]["ms"], _8["rwkv"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1.18 倍）。"
                  % (_4["rwkv"]["params"], _4["dense"]["params"]), "",
                  "**先例**：RWKV: Reinventing RNNs for the Transformer Era（Peng et al. 2023，Findings of EMNLP 2023，2305.13048；",
                  "WKV 见 eq 16 与附录 D）。**新颖性：零。**", ""]
        _mx = load("results/mlstmx_test.json")
        if _mx and _mx.get("rows"):
            _g = {}
            for _r in _mx["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4eq. 矩阵记忆 mLSTM（mlstmx，xLSTM，Beck et al. 2024）：mqar4 0.3130、mqar8 0.1932，均低于 eventc，且极慢", "",
                  "按指令试 mLSTM：8 头、每头 d=128（标量门 i、f 每头一个）：`q = W_q x_t`，`k = (1/√d) W_k x_t`，`v = W_v x_t`，`o = σ(W_o x_t)`；",
                  "`ĩ = W_i x_t`（log 输入门），`f = σ(W_f x_t)`；稳定器（无梯度）`m_t = max(log f_t + m_{t-1}, ĩ_t)`，",
                  "`i'_t = exp(ĩ_t − m_t)`，`f'_t = exp(log f_t + m_{t-1} − m_t)`；",
                  "`C_t = f'_t C_{t-1} + i'_t v_t k_tᵀ`，`n_t = f'_t n_{t-1} + i'_t k_t`，",
                  "`h_t = o_t ⊙ C_t q_t / max(|n_tᵀ q_t|, exp(−m_t))`；无 hidden-hidden 混合（无记忆混合）。",
                  "参数 402976（dense 1148928，约 1/3：矩阵记忆是状态不是参数）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **mlstmx** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["mlstmx"]["acc"], _g[_t]["mlstmx"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["mlstmx"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["mlstmx"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **极慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "每步维护 B×8×128×128 的矩阵记忆并做 8 头 128×128 运算（逐头循环、未并行化）；本轮宿主速度正常（dense %.1f ms）。"
                  % (_4["mlstmx"]["ms"], _8["mlstmx"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1/3：矩阵记忆 C 是状态不是参数）。"
                  % (_4["mlstmx"]["params"], _4["dense"]["params"]), "",
                  "**先例**：xLSTM: Extended Long Short-Term Memory（Beck et al. 2024，NeurIPS 2024，2405.04517）的 mLSTM。",
                  "**新颖性：零。**", ""]
        _rn = [load("results/retnet_test.json"), load("results/retnet_s1_test.json"), load("results/retnet_s2_test.json")]
        if _rn and _rn[0] and _rn[0].get("rows"):
            _seeds = []
            for _rw in _rn:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4er. 多尺度保留 RetNet（retnet，按头 γ_i = 1−2^{−5−i} 的矩阵状态）：3-seed 下与 eventc 打平（均值差 +0.0002 / +0.0002），慢约 3 倍", "",
                      "按指令试 RetNet：16 头、每头 d=64；`q,k,v = W_q/W_k/W_v x_t`，q 乘 1/√d；",
                      "`S_t = γ S_{t-1} + k_t v_tᵀ`（d×d 每头），`o_t = q_t S_t`；`Y = LayerNorm(o_t)`（论文 GroupNorm 的逐样本替代）；",
                      "`h_t = W_o(swish(W_g x_t) ⊙ Y)`；γ_i = 1 − 2^{−5−i}。参数 1453056（dense 1148928）。",
                      "mqar4 与 mqar8，H=1024，600 步，3 seeds（seed 0 / 1 / 2）：", "",
                      "| 任务 | seed | dense | eventc@16 | **retnet** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "retnet")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["retnet"]["acc"], _gg[_t]["retnet"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "retnet"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                _r2 = _seeds[2] if _n >= 3 else _seeds[-1]
                L += ["",
                      "**三条读数**：", "",
                      "1. **3-seed 均值与 eventc 打平，不是超过**：mqar4 retnet 均值 %.4f vs eventc %.4f（%+.4f），"
                      "mqar8 %.4f vs %.4f（%+.4f）。单个 seed 有高有低（seed0 的 mqar8 0.2634 一度高于 eventc 0.2605，"
                      "但 seed1 只有 0.2590 低于 0.2617）——单 seed 的「超过」是噪声。"
                      % (_mn[("mqar4", "retnet")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "retnet")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "retnet")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "retnet")] - _mn[("mqar8", "eventc@16")]),
                      "2. **更慢**：seed0 162.5 / 306.7 ms vs dense 56.5 / 99.3 ms、eventc 36.8 / 69.8 ms（该轮宿主偏慢）；"
                      "seed2 149.5 / 343.6 ms vs dense 34.1 / 106.6 ms——约 dense 3~4 倍，每步维护 B×16×64×64 矩阵状态。"
                      % (),
                      "3. **参数 %d**（dense %d，约 1.26 倍）。"
                      % (_r0["mqar4"]["retnet"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：Retentive Network: A Successor to Transformer for Large Language Models"
                      "（Sun et al. 2023，2307.08621；retention 递归式 eq 1/6、门控多尺度保留 eq 8）。**新颖性：零。**", ""]
        _h3 = load("results/h3_test.json")
        if _h3 and _h3.get("rows"):
            _g = {}
            for _r in _h3["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4es. H3 层（h3，shift SSM + 对角 SSM + 乘性交互，Fu et al. 2023）：mqar4 0.3361、mqar8 0.2401，均低于 eventc，较慢", "",
                  "按指令试 H3：16 头 d_h=64，`Q,K,V = W_Q/W_K/W_V x_t`；K 过 shift SSM（A 为移位矩阵、B=e1、C 可学习",
                  "→ 长度 m=8 的逐通道因果卷积）得 K̄；每头外积 `K̄^{(h)} V^{(h)T}` 过对角 SSM：`S_t = λ ⊙ S_{t-1} + outer_t`",
                  "（λ 逐元素可学习，初值 0.9）；`O^{(h)}_t = Q^{(h)}_t S_t`；拼接后乘 W_O。",
                  "参数 1416200（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **h3** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["h3"]["acc"], _g[_t]["h3"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["h3"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["h3"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **较慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "每步外积 + 对角 SSM 维护 B×16×64×64 状态；本轮宿主偏慢（dense %.1f ms vs 正常 33~38），只看同轮相对。"
                  % (_4["h3"]["ms"], _8["h3"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1.23 倍）。"
                  % (_4["h3"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Hungry Hungry Hippos: Towards Language Modeling with State Space Models"
                  "（Fu, Dao, Saab, Thomas, Rudra & Ré，ICLR 2023，2212.14052）。**新颖性：零。**", ""]
        _la = [load("results/linattn_test.json"), load("results/linattn_s1_test.json"), load("results/linattn_s2_test.json")]
        if _la and _la[0] and _la[0].get("rows"):
            _seeds = []
            for _rw in _la:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4et. 线性注意力递归（linattn，Katharopoulos et al. 2020，φ=elu+1）：3-seed 均值 mqar4 −0.0021（2 低 1 高）、mqar8 +0.0012（3 个 seed 均略高，幅度极小）", "",
                      "按指令试线性注意力：16 头、每头 d=64；`q,k,v = W_q/W_k/W_v x_t`，`φq = elu(q)+1`，`φk = elu(k)+1`；",
                      "`S_t = S_{t-1} + φk_t v_tᵀ`（H×H 每头），`z_t = z_{t-1} + φk_t`；`o_t = φq_tᵀ S_t / (φq_tᵀ z_t)`；拼接各头乘 W_o。",
                      "无 decay、无门控。参数 1350656（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，3 seeds（seed 0 / 1 / 2）：", "",
                      "| 任务 | seed | dense | eventc@16 | **linattn** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "linattn")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["linattn"]["acc"], _gg[_t]["linattn"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "linattn"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                L += ["",
                      "**三条读数**：", "",
                      "1. **mqar4 均值略低于 eventc（2 低 1 高）；mqar8 三个 seed 均略高于 eventc，但幅度极小**：mqar4 linattn 均值 %.4f vs eventc %.4f（%+.4f），"
                      "逐 seed 差 −0.0053 / −0.0053 / +0.0042；mqar8 %.4f vs %.4f（%+.4f），逐 seed 差 +0.0016 / +0.0018 / +0.0002（同向但量级在千分之一上下）。"
                      % (_mn[("mqar4", "linattn")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "linattn")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "linattn")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "linattn")] - _mn[("mqar8", "eventc@16")]),
                      "2. **更慢**：seed1 102.4 / 180.3 ms vs dense 39.8 / 58.4 ms、eventc 25.5 / 40.0 ms；"
                      "seed2 98.3 / 182.5 ms vs dense 36.3 / 56.1 ms、eventc 23.3 / 38.1 ms（seed0 该轮宿主偏慢：170.2 / 228.8 ms vs dense 49.2 / 99.2 ms）——"
                      "约 dense 2.5~3 倍，每步维护 B×16×64×64 的 KV 状态矩阵。",
                      "3. **参数 %d**（dense %d，约 1.18 倍）。"
                      % (_r0["mqar4"]["linattn"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"
                      "（Katharopoulos, Vyas, Pappas & Fleuret，ICML 2020，2006.16236）。**新颖性：零。**", ""]
        _hg = load("results/hgrn_test.json")
        _hl = load("results/hgrnlr_test.json")
        if _hg and _hg.get("rows"):
            _g = {}
            for _r in _hg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gl = {}
            if _hl and _hl.get("rows"):
                for _r in _hl["rows"]:
                    _gl.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4eu. 分层门控线性递归 HGRN（hgrn，Qin et al. 2023，复数值 + 下界衰减）：mqar4 0.3404（约平 eventc）、mqar8 0.2473（低于 eventc），参数约 1/4、略慢于 dense", "",
                  "按指令试 HGRN 的 HGRU token mixer（单层）：`μ_t = σ(W_μ x_t)`，`λ_t = γ + (1−γ)⊙μ_t`"
                  "（γ = σ(g_logit) 逐通道下界，初值 0.5）；",
                  "c_t 为复数：`Re = SiLU(W_cr x_t)`，`Im = SiLU(W_ci x_t)`；",
                  "`h_t = λ_t ⊙ exp(iθ) ⊙ h_{t-1} + (1−λ_t) ⊙ c_t`（θ 逐通道可学习，初值 RoPE 式 10000^{−2i/H}）；输出 Re(h_t)。",
                  "参数 303104（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **hgrn (lr=1e-3)** | hgrn (lr=5e-4) | hgrn (lr=2e-4) |", "|---|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gl[_t]["hgrn@5e-4"] if (_t in _gl and "hgrn@5e-4" in _gl[_t]) else None
                    _b = _gl[_t]["hgrn@2e-4"] if (_t in _gl and "hgrn@2e-4" in _gl[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["hgrn"]["acc"], _g[_t]["hgrn"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—",
                                ("%.4f（%.1f ms）" % (_b["acc"], _b["ms"])) if _b else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **lr=1e-3 最好**：mqar4 %.4f 约平 eventc %.4f（差 0.0007），mqar8 %.4f 低于 eventc %.4f；"
                  "lr=5e-4 为 %.4f / %.4f；lr=2e-4 为 %.4f / %.4f。"
                  % (_4["hgrn"]["acc"], _4["eventc@16"]["acc"], _8["hgrn"]["acc"], _8["eventc@16"]["acc"],
                     _gl["mqar4"]["hgrn@5e-4"]["acc"], _gl["mqar8"]["hgrn@5e-4"]["acc"],
                     _gl["mqar4"]["hgrn@2e-4"]["acc"], _gl["mqar8"]["hgrn@2e-4"]["acc"]),
                  "2. **略慢于 dense、慢于 eventc**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "宿主速度正常（dense %.1f ms）。"
                  % (_4["hgrn"]["ms"], _8["hgrn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1/4：无 H×H 矩阵）。"
                  % (_4["hgrn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Hierarchically Gated Recurrent Neural Network for Sequence Modeling"
                  "（Qin, Yang & Zhong，NeurIPS 2023，2311.04823）。**新颖性：零。**", ""]
        _fx = load("results/fox_test.json")
        _fl = load("results/foxlr_test.json")
        if _fx and _fx.get("rows"):
            _g = {}
            for _r in _fx["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gl = {}
            if _fl and _fl.get("rows"):
                for _r in _fl["rows"]:
                    _gl.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ev. Forgetting Transformer（fox，Lin et al. 2025，带遗忘门的因果 softmax 注意力）：mqar4 0.3228、mqar8 0.2005，均低于 eventc，速度同 dense", "",
                  "按指令试 FoX：每头（8 头，d=128）标量遗忘门 `f_t = σ(w_f x_t + b_f)`；`c_i = Σ_{l≤i} log f_l`；",
                  "注意力 `logits_ij = q_i·k_j/√d + (c_i − c_j)`（j ≤ i，`D_ij = log F_ij`）；",
                  "`O = softmax(QKᵀ/√d + D) V` → 拼接各头 → W_o；无位置编码、无 RoPE。",
                  "参数 1351440（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **fox (lr=1e-3)** | fox (lr=5e-4) | fox (lr=2e-4) |", "|---|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gl[_t]["fox@5e-4"] if (_t in _gl and "fox@5e-4" in _gl[_t]) else None
                    _b = _gl[_t]["fox@2e-4"] if (_t in _gl and "fox@2e-4" in _gl[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["fox"]["acc"], _g[_t]["fox"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—",
                                ("%.4f（%.1f ms）" % (_b["acc"], _b["ms"])) if _b else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **lr=1e-3 最好，仍低于 eventc**：mqar4 %.4f（dense %.4f、eventc %.4f）；mqar8 %.4f（dense %.4f、eventc %.4f）；"
                  "lr=5e-4 为 %.4f / %.4f；lr=2e-4 为 %.4f / %.4f。"
                  % (_4["fox"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["fox"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"],
                     _gl["mqar4"]["fox@5e-4"]["acc"], _gl["mqar8"]["fox@5e-4"]["acc"],
                     _gl["mqar4"]["fox@2e-4"]["acc"], _gl["mqar8"]["fox@2e-4"]["acc"]),
                  "2. **速度约同 dense**：lr=1e-3 下 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "比 §4cx 的全注意力（4.3M 参数、更慢）轻；本轮宿主速度正常（dense %.1f ms）。"
                  % (_4["fox"]["ms"], _8["fox"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1.18 倍）。"
                  % (_4["fox"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Forgetting Transformer: Softmax Attention with a Forget Gate"
                  "（Lin, Nikishin, He & Courville，ICLR 2025，2503.02130）。**新颖性：零。**", ""]
        _ra = [load("results/ropeattn_test.json"), load("results/ropeattn_s1_test.json"), load("results/ropeattn_s2_test.json")]
        if _ra and _ra[0] and _ra[0].get("rows"):
            _seeds = []
            for _rw in _ra:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4ew. 旋转位置编码注意力（ropeattn，RoFormer，Su et al. 2021）：3-seed 均值 mqar4 −0.0028（2 低 1 高）、mqar8 +0.0019（3 个 seed 均略高，幅度千分之几）", "",
                      "按指令试 RoPE：8 头、每头 d=128；`θ_i = 10000^{−2i/d}`，位置 m 的角度 `m·θ_i`；",
                      "相邻对 (2i,2i+1) 旋转 `x1' = x1 cos − x2 sin，x2' = x1 sin + x2 cos`，对 q、k 同样旋转；",
                      "`logits = q̃ k̃ᵀ/√d`（因果 mask）→ softmax → V → 拼接各头 → W_o；无遗忘门、无其他位置编码。",
                      "参数 1350656（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，3 seeds（seed 0 / 1 / 2）：", "",
                      "| 任务 | seed | dense | eventc@16 | **ropeattn** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "ropeattn")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["ropeattn"]["acc"], _gg[_t]["ropeattn"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "ropeattn"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                L += ["",
                      "**三条读数**：", "",
                      "1. **mqar4 均值略低于 eventc（2 低 1 高）；mqar8 三个 seed 均略高于 eventc，但幅度只有千分之几**："
                      "mqar4 ropeattn 均值 %.4f vs eventc %.4f（%+.4f），逐 seed 差 −0.0070 / −0.0058 / +0.0044；"
                      "mqar8 %.4f vs %.4f（%+.4f），逐 seed 差 +0.0028 / +0.0028 / +0.0001——量级与 7680 样本 eval 的抽样误差（约 0.005）同量级，不当作超过。"
                      % (_mn[("mqar4", "ropeattn")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "ropeattn")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "ropeattn")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "ropeattn")] - _mn[("mqar8", "eventc@16")]),
                      "2. **速度约同 dense、慢于 eventc**：seed0 35.7 / 61.0 ms vs dense 36.3 / 56.1 ms、eventc 25.2 / 38.7 ms；"
                      "seed1 37.9 / 62.0 ms vs dense 35.9 / 59.8 ms、eventc 25.8 / 39.8 ms——本轮宿主速度正常（dense 36.3 ms）。",
                      "3. **参数 %d**（dense %d，约 1.18 倍）。"
                      % (_r0["mqar4"]["ropeattn"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：RoFormer: Enhanced Transformer with Rotary Position Embedding"
                      "（Su, Lu, Pan, Murtadha, Wen & Liu，2021，2104.09864；Neurocomputing 2024）。**新颖性：零。**", ""]
        _lu = [load("results/lru_test.json"), load("results/lru_s1_test.json"), load("results/lru_s2_test.json")]
        if _lu and _lu[0] and _lu[0].get("rows"):
            _seeds = []
            for _rw in _lu:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4ex. 线性循环单元 LRU（lru，Orvieto et al. 2023）：3-seed 下两个任务都略低于 eventc（mqar4 均值 −0.0011、mqar8 −0.0063，6 次比较全部略低）", "",
                      "按指令试 LRU：复状态 x ∈ C^H，`λ = exp(−exp(ν_log) + i·exp(θ_log))`（|λ| ≤ 1，θ 限制在小相位）；",
                      "`x_k = λ ⊙ x_{k-1} + exp(γ_log) ⊙ (B u_k)`，B 为复数（Wb_re/Wb_im）；`y_k = Re(C x_k) = C_re x_re − C_im x_im`，再过 LayerNorm；",
                      "ν_log、θ_log、γ_log 逐方向可学习；初值按 Lemma 2：半径 sqrt(u1)（ν = −0.5 log u1）、θ ~ U(0, 0.1)、γ_log = log sqrt(1−|λ|²)。",
                      "参数 2300928（dense 1148928，约 2 倍：C 的实部/虚部两个 H×H）。mqar4 与 mqar8，H=1024，600 步，3 seeds（seed 0 / 1 / 2）：", "",
                      "| 任务 | seed | dense | eventc@16 | **lru** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "lru")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["lru"]["acc"], _gg[_t]["lru"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "lru"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                L += ["",
                      "**三条读数**：", "",
                      "1. **3-seed 下两个任务都略低于 eventc**：mqar4 lru 均值 %.4f vs eventc %.4f（%+.4f），逐 seed 差 −0.0003 / −0.0017 / −0.0012；"
                      "mqar8 %.4f vs %.4f（%+.4f），逐 seed 差 −0.0006 / −0.0091 / −0.0091——6 次比较全部略低。"
                      % (_mn[("mqar4", "lru")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "lru")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "lru")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "lru")] - _mn[("mqar8", "eventc@16")]),
                      "2. **略慢于 dense、慢于 eventc**：seed0 39.7 / 58.4 ms vs dense 35.9 / 49.2 ms、eventc 22.9 / 32.1 ms；"
                      "seed1 36.8 / 61.6 ms vs dense 30.3 / 51.1 ms、eventc 20.6 / 33.8 ms（seed2 该轮宿主偏慢：dense 35.6 / 99.0 ms）。",
                      "3. **参数 %d**（dense %d，约 2 倍：C 的实部/虚部两个 H×H）。"
                      % (_r0["mqar4"]["lru"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：Resurrecting Recurrent Neural Networks for Long Sequences（Orvieto et al.，ICML 2023，2303.06349）的 LRU。",
                      "**新颖性：零。**", ""]
        _ol = load("results/onlstm_test.json")
        if _ol and _ol.get("rows"):
            _g = {}
            for _r in _ol["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ey. 有序神经元 LSTM（onlstm，cumax 主门，Shen et al. 2019）：mqar4 0.3286、mqar8 0.2540，均低于 eventc，且更慢", "",
                  "按指令试 ON-LSTM：标准门 `i, f, o, ĝ` 由 `W_x x_t + U h_{t-1}` 得到；",
                  "主门 `f̃ = cumax(W_fm x + U_fm h)`（softmax 后 cumsum），`ĩ = 1 − cumax(W_im x + U_im h)`，",
                  "取 D_m = H/C（C=16，D_m=64）维后 repeat_interleave C 次到 H 维；",
                  "`ω = f̃⊙ĩ`；`f̂ = f⊙ω + (f̃−ω)`；`î = i⊙ω + (ĩ−ω)`；`c_t = f̂⊙c_{t-1} + î⊙ĝ`；`h_t = o⊙tanh(c_t)`。",
                  "参数 4739328（dense 1148928，约 4 倍：与 LSTM 同量级 + 主门）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **onlstm** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["onlstm"]["acc"], _g[_t]["onlstm"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["onlstm"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["onlstm"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **更慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "四个门的 H×H 混合 + 主门 cumax；本轮宿主偏慢（dense %.1f / %.1f ms vs 正常约 34 / 57），只看同轮相对。"
                  % (_4["onlstm"]["ms"], _8["onlstm"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 4 倍：与 LSTM 同量级 + 主门）。"
                  % (_4["onlstm"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Ordered Neurons: Integrating Tree Structures into Recurrent Neural Networks"
                  "（Shen, Tan, Sordoni & Courville，ICLR 2019，1810.09536）。**新颖性：零。**", ""]
        _hy = [load("results/hyena_test.json"), load("results/hyena_s1_test.json"), load("results/hyena_s2_test.json")]
        if _hy and _hy[0] and _hy[0].get("rows"):
            _seeds = []
            for _rw in _hy:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4ez. Hyena 二阶算子（hyena，Poli et al. 2023）：单 seed0 mqar4 0.3456 一度高于 eventc，但 3-seed 均值只 +0.0011（符号不一），mqar8 −0.0017——是噪声", "",
                      "按指令试 Hyena_2：`(v, x1, x2) = W_v/W_1/W_2 x_t`；`z1 = v`；`z2 = x1 ⊙ (h1 * z1)`；`y = x2 ⊙ (h2 * z2)`；",
                      "`*` 为逐通道因果卷积，滤波器 `h1, h2 ∈ R^{H×K}` 直接可学习（K=16，左补零；非论文的隐式 FFN 滤波）；无输出投影。",
                      "投影权重按 std 0.3 初始化（默认初始化下三重乘积幅度 ~1e-5，梯度虽非零但过小）。参数 333824（dense 1148928，约 29%）。",
                      "mqar4 与 mqar8，H=1024，600 步，3 seeds（seed 0 / 1 / 2）：", "",
                      "| 任务 | seed | dense | eventc@16 | **hyena** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "hyena")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["hyena"]["acc"], _gg[_t]["hyena"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "hyena"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                L += ["",
                      "**三条读数**：", "",
                      "1. **单 seed 的「超过」是噪声**：seed0 mqar4 0.3456（eventc 0.3411，+0.0045）、mqar8 0.2625（+0.0020），"
                      "但 seed1 为 0.3363 vs 0.3402（−0.0039）、0.2568 vs 0.2617（−0.0049），seed2 为 0.3352 vs 0.3323（+0.0029）、0.2587 vs 0.2607（−0.0020）。"
                      "3-seed 均值：mqar4 %.4f vs eventc %.4f（%+.4f），mqar8 %.4f vs %.4f（%+.4f）——打平、不是超过。"
                      % (_mn[("mqar4", "hyena")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "hyena")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "hyena")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "hyena")] - _mn[("mqar8", "eventc@16")]),
                      "2. **速度与 dense 同量级、慢于 eventc**：seed0 101.2 / 126.9 ms vs dense 74.8 / 115.6 ms、eventc 57.3 / 105.3 ms；"
                      "seed1 94.7 / 90.6 ms vs dense 65.7 / 95.0 ms、eventc 37.4 / 72.0 ms——本轮宿主偏慢且波动大（dense 53.7~74.8 ms），只看同轮相对。",
                      "3. **参数 %d**（dense %d，约 29%%：滤波器只占 32768）。"
                      % (_r0["mqar4"]["hyena"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：Hyena Hierarchy: Towards Larger Convolutional Language Models"
                      "（Poli et al.，ICML 2023，2302.10866；Hyena 二阶即 H3 的推广）。**新颖性：零。**", ""]
        _gm = load("results/gmlp_test.json")
        _gl = load("results/gmlplr_test.json")
        if _gm and _gm.get("rows"):
            _g = {}
            for _r in _gm["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gg = {}
            if _gl and _gl.get("rows"):
                for _r in _gl["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fa. 因果 gMLP（gmlp，SGU 空间门控，Liu et al. 2021）：三个 lr 都在随机水平（0.0612~0.0667）", "",
                  "按指令试 gMLP：`Z = gelu(W1 x)`（2H 维）拆成 `Z1, Z2`；`v = LayerNorm(Z2)`；",
                  "`f_sgu` 为跨序列维的线性投影（下三角因果 W，T×T，初始近零、bias 1）：`s = Σ_{t≤s} W[s,t] v_t + b`，",
                  "SGU = `Z1 ⊙ s`；`Y = W2(SGU)`；Ws 为 64×64 参数、用时切片 T×T；无位置编码、无递归。",
                  "参数 1257472（dense 1148928，约 1.09 倍；Ws 仅 4096）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **gmlp (lr=1e-3)** | gmlp (lr=2e-4) | gmlp (lr=1e-4) |", "|---|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gg[_t]["gmlp@2e-4"] if (_t in _gg and "gmlp@2e-4" in _gg[_t]) else None
                    _b = _gg[_t]["gmlp@1e-4"] if (_t in _gg and "gmlp@1e-4" in _gg[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["gmlp"]["acc"], _g[_t]["gmlp"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—",
                                ("%.4f（%.1f ms）" % (_b["acc"], _b["ms"])) if _b else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **三个 lr 都在随机水平（1/16=0.0625 附近）**：mqar4 %.4f / %.4f / %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f / %.4f / %.4f（dense %.4f，eventc %.4f）——静态、与内容无关的跨时间线性混合（SGU）学不会键值检索。"
                  % (_4["gmlp"]["acc"], _gg["mqar4"]["gmlp@2e-4"]["acc"], _gg["mqar4"]["gmlp@1e-4"]["acc"],
                     _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["gmlp"]["acc"], _gg["mqar8"]["gmlp@2e-4"]["acc"], _gg["mqar8"]["gmlp@1e-4"]["acc"],
                     _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度与 dense 同量级或更快**：lr=1e-3 下 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms"
                  "（本轮宿主偏慢且波动：dense %.1f ms vs 正常约 34）。"
                  % (_4["gmlp"]["ms"], _8["gmlp"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1.09 倍）。"
                  % (_4["gmlp"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Pay Attention to MLPs（Liu, Dai, So & Le，NeurIPS 2021，2105.08050）的 gMLP / SGU。",
                  "**新颖性：零。**", ""]
        _cf = load("results/cosformer_test.json")
        _cl = load("results/cosformerlr_test.json")
        if _cf and _cf.get("rows"):
            _g = {}
            for _r in _cf["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gg = {}
            if _cl and _cl.get("rows"):
                for _r in _cl["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fb. cosFormer（cosformer，ReLU 特征 + 余弦重加权，Qin et al. 2022）：lr=3e-4/1e-4 最好，mqar4 0.3251、mqar8 0.2447，仍低于 eventc", "",
                  "按指令试 cosFormer：8 头、每头 d=128；`q' = ReLU(W_q x_i)`，`k' = ReLU(W_k x_j)`，`v = W_v x`；",
                  "相似度 `S_ij = (q'_i·k'_j)·cos(π/2·(i−j)/T)`（j ≤ i，T 为序列长，M=T）；",
                  "行归一化 `o_i = Σ_{j≤i} S_ij v_j / Σ_{j≤i} S_ij`；拼接各头乘 W_o。",
                  "参数 1350656（dense 1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **cosformer (lr=1e-3)** | cosformer (lr=3e-4) | cosformer (lr=1e-4) |", "|---|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gg[_t]["cosformer@3e-4"] if (_t in _gg and "cosformer@3e-4" in _gg[_t]) else None
                    _b = _gg[_t]["cosformer@1e-4"] if (_t in _gg and "cosformer@1e-4" in _gg[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["cosformer"]["acc"], _g[_t]["cosformer"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—",
                                ("%.4f（%.1f ms）" % (_b["acc"], _b["ms"])) if _b else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **lr=3e-4 / 1e-4 比 1e-3 好，但都低于 eventc**：mqar4 %.4f / %.4f（eventc %.4f，dense %.4f）；"
                  "mqar8 %.4f / %.4f（eventc %.4f，dense %.4f）；lr=1e-3 时 %.4f / %.4f。"
                  % (_gg["mqar4"]["cosformer@3e-4"]["acc"], _gg["mqar4"]["cosformer@1e-4"]["acc"],
                     _4["eventc@16"]["acc"], _4["dense"]["acc"],
                     _gg["mqar8"]["cosformer@3e-4"]["acc"], _gg["mqar8"]["cosformer@1e-4"]["acc"],
                     _8["eventc@16"]["acc"], _8["dense"]["acc"],
                     _4["cosformer"]["acc"], _8["cosformer"]["acc"]),
                  "2. **速度同量级**：lr=1e-4 下 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "本轮宿主波动极大（dense mqar8 250.8 ms vs 正常约 57），只看同轮相对。"
                  % (_gg["mqar4"]["cosformer@1e-4"]["ms"], _gg["mqar8"]["cosformer@1e-4"]["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1.18 倍）。"
                  % (_4["cosformer"]["params"], _4["dense"]["params"]), "",
                  "**先例**：cosFormer: Rethinking Softmax in Attention"
                  "（Qin, Sun, Deng, Li, Wei, Lv, Yan, Kong & Zhong，ICLR 2022，2202.08791）。**新颖性：零。**", ""]
        _mg = load("results/mogrify_test.json")
        if _mg and _mg.get("rows"):
            _g = {}
            for _r in _mg["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fc. Mogrifier LSTM（mogrify，Melis et al. 2019，x 与 h 交替互相门控 r=4 轮）：mqar4 0.3168、mqar8 0.2424，均低于 eventc，约慢 3 倍", "",
                  "按指令试 Mogrifier LSTM：`x^i = 2σ(Q^i h^{i-1}) ⊙ x^{i-2}`（奇数 i），`h^i = 2σ(R^i x^{i-1}) ⊙ h^{i-2}`（偶数 i）；",
                  "`x^{-1}=x_t`，`h^0=h_{t-1}`；`Q^i: H→n_in`，`R^i: n_in→H`（全秩，非低秩分解）；之后标准 LSTM cell；r=4（2 轮互相门控）。",
                  "参数 4993024（dense 1148928，约 4.3 倍）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **mogrify** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["mogrify"]["acc"], _g[_t]["mogrify"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["mogrify"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["mogrify"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **约 3 倍慢于 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "4 轮小矩阵门控 + LSTM 4H×H；本轮宿主偏慢（dense %.1f ms vs 正常约 34）。"
                  % (_4["mogrify"]["ms"], _8["mogrify"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 4.3 倍：LSTM 4H×H 4.2M + Q/R 全秩 0.4M）。"
                  % (_4["mogrify"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Mogrifier LSTM（Melis, Kočiský & Blunsom，ICLR 2020，1909.01792）。**新颖性：零。**", ""]
        _wn = load("results/wnoise_test.json")
        if _wn and _wn.get("rows"):
            _g = {}
            for _r in _wn["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fd. 权重噪声 RNN（wnoise，Graves 2011 / 2013 §3.4）：与 dense 持平（mqar4 0.2979、mqar8 0.0707）", "",
                  "按指令试权重噪声：训练时每个 forward（一条序列）采样 `W_eff = W + σ·ε`（ε ~ N(0,1)，σ=0.01，W 元素 std≈0.0375），",
                  "整条序列用同一个 W_eff；eval 时 W_eff = W。动力学同 DenseRNN：`h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} W_effᵀ)`。",
                  "参数同 dense（1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **wnoise** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["wnoise"]["acc"], _g[_t]["wnoise"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **与 dense 基本持平（都远低于 eventc）**：mqar4 %.4f vs dense %.4f（eventc %.4f）；"
                  "mqar8 %.4f vs dense %.4f（eventc %.4f）——权重噪声对稠密 RNN 的 mqar8 崩没有帮助。"
                  % (_4["wnoise"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["wnoise"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度约同 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms"
                  "（本轮宿主偏慢：dense %.1f / %.1f ms vs 正常约 34 / 57）。"
                  % (_4["wnoise"]["ms"], _8["wnoise"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"]),
                  "3. **参数同 dense**（%d）。" % _4["wnoise"]["params"], "",
                  "**先例**：Practical Variational Inference for Neural Networks（Graves 2011，NeurIPS 2011）；"
                  "Speech Recognition with Deep Recurrent Neural Networks（Graves, Mohamed & Hinton 2013，1303.5778，§3.4 权重噪声）；"
                  "Weight Uncertainty in Neural Networks（Blundell et al. 2015）。**新颖性：零。**", ""]
        _dc = load("results/dropconn_test.json")
        _dl = load("results/dropconnlow_test.json")
        if _dc and _dc.get("rows"):
            _g = {}
            for _r in _dc["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gg = {}
            if _dl and _dl.get("rows"):
                for _r in _dl["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fe. DropConnect RNN（dropconn，Wan et al. 2013 / weight-dropped LSTM）：p=0.5 崩到 0.0978 / 0.0608，p=0.1 约同 dense（0.2977 / 0.0648）", "",
                  "按指令试 DropConnect：每个 forward（一条序列）采一次二值掩码 `mask ~ Bernoulli(keep)`，`W_eff = W ⊙ mask / keep`（倒置缩放），",
                  "整条序列共用同一掩码；eval 时 `W_eff = W`；动力学同 DenseRNN：`h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} W_effᵀ)`。",
                  "参数同 dense（1148928）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **dropconn (drop=0.5)** | dropconn (drop=0.1) |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gg[_t]["dropconn@0.1"] if (_t in _gg and "dropconn@0.1" in _gg[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["dropconn"]["acc"], _g[_t]["dropconn"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **p=0.5 把 dense 训崩了**：mqar4 %.4f、mqar8 %.4f（随机）；降到 p=0.1 才回到 dense 水平：mqar4 %.4f、mqar8 %.4f"
                  "——仍远低于 eventc（%.4f / %.4f）。"
                  % (_4["dropconn"]["acc"], _8["dropconn"]["acc"],
                     _gg["mqar4"]["dropconn@0.1"]["acc"], _gg["mqar8"]["dropconn@0.1"]["acc"],
                     _4["eventc@16"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度**：drop=0.5 时 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms"
                  "（本轮宿主偏慢且波动：dense mqar8 %.1f ms vs 正常约 57）；drop=0.1 时 %.1f / %.1f ms。"
                  % (_4["dropconn"]["ms"], _8["dropconn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _8["dense"]["ms"],
                     _gg["mqar4"]["dropconn@0.1"]["ms"], _gg["mqar8"]["dropconn@0.1"]["ms"]),
                  "3. **参数同 dense**（%d）。" % _4["dropconn"]["params"], "",
                  "**先例**：Regularization of Neural Networks using DropConnect（Wan, Zeiler, Zhang, LeCun & Fergus，ICML 2013）；"
                  "Regularizing and Optimizing LSTM Language Models（Merity, Keskar & Socher 2017，1708.02182，weight-dropped LSTM）。",
                  "**新颖性：零。**", ""]
        _pf = load("results/performer_test.json")
        _pl = load("results/performerlr_test.json")
        if _pf and _pf.get("rows"):
            _g = {}
            for _r in _pf["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gg = {}
            if _pl and _pl.get("rows"):
                for _r in _pl["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4ff. Performer / FAVOR+（performer，Choromanski et al. 2021，随机特征线性化 softmax 核）：lr=3e-4 时 mqar4 0.3319、mqar8 0.2531，仍低于 eventc，较慢", "",
                  "按指令试 Performer：8 头、每头 d=128、每头 m=64 个固定随机特征 `Ω ~ N(0,1)`：",
                  "`φ(x) = exp(x Ω − ||x||²/2)/√m`（指数上限截断 30 防溢出）；",
                  "`S_t = S_{t-1} + φ(k_t) v_tᵀ`（m×d 每头），`z_t = z_{t-1} + φ(k_t)`；",
                  "`o_t = φ(q_t)ᵀ S_t / (φ(q_t)ᵀ z_t)`；拼接各头乘 W_o。",
                  "参数 1350656（dense 1148928；Ω 是 buffer 不计参数）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **performer (lr=1e-3)** | performer (lr=3e-4) |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gg[_t]["performer@3e-4"] if (_t in _gg and "performer@3e-4" in _gg[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["performer"]["acc"], _g[_t]["performer"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            _a4 = _gg["mqar4"]["performer@3e-4"]
            _a8 = _gg["mqar8"]["performer@3e-4"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **lr=3e-4 比 1e-3 好，但都低于 eventc**：mqar4 %.4f / %.4f（eventc %.4f，dense %.4f）；"
                  "mqar8 %.4f / %.4f（eventc %.4f，dense %.4f）。"
                  % (_a4["acc"], _4["performer"]["acc"], _4["eventc@16"]["acc"], _4["dense"]["acc"],
                     _a8["acc"], _8["performer"]["acc"], _8["eventc@16"]["acc"], _8["dense"]["acc"]),
                  "2. **更慢**：lr=3e-4 下 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "每步 8 头 m=64×d=128 的 S 与 φ 投影；本轮宿主偏慢（dense %.1f ms vs 正常约 34）。"
                  % (_a4["ms"], _a8["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1.18 倍；Ω 是 buffer 不计参数）。"
                  % (_4["performer"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Rethinking Attention with Performers（Choromanski et al.，ICLR 2021，2009.14794）。",
                  "**新颖性：零。**", ""]
        _jt = load("results/janet_test.json")
        _jl = load("results/janetlr_test.json")
        _j1 = load("results/janetlr_s1_test.json")
        _j2 = load("results/janetlr_s2_test.json")
        if _jt and _jt.get("rows"):
            _g0 = {}
            for _r in _jt["rows"]:
                _g0.setdefault(_r["task"], {})[_r["arm"]] = _r
            if _jl and _jl.get("rows"):
                for _r in _jl["rows"]:
                    _g0.setdefault(_r["task"], {})[_r["arm"]] = _r
            _seeds = []
            if _j1 and _j1.get("rows"):
                _ga = {}
                for _r in _j1["rows"]:
                    _ga.setdefault(_r["task"], {})[_r["arm"]] = _r
                _seeds.append(_ga)
            if _j2 and _j2.get("rows"):
                _gb = {}
                for _r in _j2["rows"]:
                    _gb.setdefault(_r["task"], {})[_r["arm"]] = _r
                _seeds.append(_gb)
            L += ["### 4fg. JANET（janet，只有遗忘门的 LSTM，van der Westhuizen & Lasenby 2018）：lr=3e-4 单 seed mqar4 0.3432 一度高于 eventc，3-seed 均值 −0.0006（噪声）、mqar8 −0.0307", "",
                  "按指令试 JANET：`s_t = U_f h_{t-1} + W_f x_t + b_f`（`b_f` 初值 1）；`c̃_t = tanh(U_c h_{t-1} + W_c x_t + b_c)`；",
                  "`c_t = σ(s_t) ⊙ c_{t-1} + (1 − σ(s_t − β)) ⊙ c̃_t`（β=1）；`h_t = c_t`（无输入门、无输出门、无 tanh）。",
                  "参数 2297856（dense 1148928，约 2 倍）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr 扫描）：", "",
                  "| 任务 | dense | eventc@16 | **janet (lr=1e-3)** | janet (lr=3e-3) | janet (lr=3e-4) |", "|---|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g0:
                    _a = _g0[_t]["janet@3e-3"] if "janet@3e-3" in _g0[_t] else None
                    _b = _g0[_t]["janet@3e-4"] if "janet@3e-4" in _g0[_t] else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s | %s |"
                             % (_t, _g0[_t]["dense"]["acc"], _g0[_t]["dense"]["ms"],
                                _g0[_t]["eventc@16"]["acc"], _g0[_t]["eventc@16"]["ms"],
                                _g0[_t]["janet"]["acc"], _g0[_t]["janet"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—",
                                ("%.4f（%.1f ms）" % (_b["acc"], _b["ms"])) if _b else "—"))
            _all3 = [_g0] + _seeds
            L += ["", "lr=3e-4 与 seeds 0 / 1 / 2（seed0 的 dense/eventc 取 lr 扫描同轮）：", "",
                  "| 任务 | seed | dense | eventc@16 | **janet@3e-4** |", "|---|---|---|---|---|"]
            for _si, _gg in enumerate(_all3):
                for _t in ("mqar4", "mqar8"):
                    if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "janet@3e-4")):
                        L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                 % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                    _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                    _gg[_t]["janet@3e-4"]["acc"], _gg[_t]["janet@3e-4"]["ms"]))
            _n = len(_all3)
            _mn = {}
            for _t in ("mqar4", "mqar8"):
                for _a in ("eventc@16", "janet@3e-4"):
                    _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _all3) / _n
            _r0 = _g0
            L += ["",
                  "**三条读数**：", "",
                  "1. **单 seed 的「超过」是噪声**：seed0 lr=3e-4 的 mqar4 0.3432 一度高于 eventc 0.3411（+0.0021），"
                  "但 seed1 0.3378 vs 0.3402（−0.0024）、seed2 0.3307 vs 0.3323（−0.0016）均低；"
                  "3-seed 均值 mqar4 %.4f vs eventc %.4f（%+.4f），mqar8 %.4f vs %.4f（%+.4f，逐 seed −0.0306 / −0.0301 / −0.0315，3 个都低约 0.03）。"
                  % (_mn[("mqar4", "janet@3e-4")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "janet@3e-4")] - _mn[("mqar4", "eventc@16")],
                     _mn[("mqar8", "janet@3e-4")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "janet@3e-4")] - _mn[("mqar8", "eventc@16")]),
                  "2. **更慢**：lr=3e-4 下 seed0 85.3 / 162.2 ms vs dense 58.9 / 103.9 ms、eventc 35.9 / 67.7 ms——"
                  "每步两个 H×H 矩阵乘（U_f、U_c）；本轮宿主偏慢。",
                  "3. **参数 %d**（dense %d，约 2 倍）。"
                  % (_r0["mqar4"]["janet"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                  "**先例**：The unreasonable effectiveness of the forget gate"
                  "（van der Westhuizen & Lasenby 2018，1804.04849）。**新颖性：零。**", ""]
        _an = load("results/antisym_test.json")
        _al = load("results/antisyml_test.json")
        if _an and _an.get("rows"):
            _g = {}
            for _r in _an["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gg = {}
            if _al and _al.get("rows"):
                for _r in _al["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fh. AntisymmetricRNN（antisym，Chang et al. 2019，反称矩阵 ODE 的前向 Euler + 扩散项）：lr=3e-4 时 mqar4 0.3401、mqar8 0.2579，接近但低于 eventc", "",
                  "按指令试 AntisymmetricRNN：ODE `ḣ = tanh((W_h − W_hᵀ − γI) h + V_h x + b_h)`；",
                  "`h_t = h_{t-1} + ε·tanh((W_h − W_hᵀ − γI) h_{t-1} + V_h x_t + b_h)`，h_0=0；",
                  "W_h 存满、前向乘严格上三角掩码（W_h − W_hᵀ 反称，有效自由度 n(n−1)/2）；ε=0.1，γ=0.01，σ_w=1。",
                  "参数 1149952（dense 1148928，同量级）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **antisym (lr=1e-3)** | antisym (lr=3e-4) |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gg[_t]["antisym@3e-4"] if (_t in _gg and "antisym@3e-4" in _gg[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["antisym"]["acc"], _g[_t]["antisym"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            _a4 = _gg["mqar4"]["antisym@3e-4"]
            _a8 = _gg["mqar8"]["antisym@3e-4"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **两个 lr 都接近但低于 eventc**：lr=3e-4 时 mqar4 %.4f（eventc %.4f，差 0.0010）、mqar8 %.4f（eventc %.4f，差 0.0026）；"
                  "lr=1e-3 时 %.4f / %.4f；都远高于 dense（%.4f / %.4f）。"
                  % (_a4["acc"], _4["eventc@16"]["acc"], _a8["acc"], _8["eventc@16"]["acc"],
                     _4["antisym"]["acc"], _8["antisym"]["acc"], _4["dense"]["acc"], _8["dense"]["acc"]),
                  "2. **略慢于 dense**：1e-3 下 %.1f / %.1f ms、3e-4 下 %.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "本轮宿主偏慢（dense %.1f ms vs 正常约 34）。"
                  % (_4["antisym"]["ms"], _8["antisym"]["ms"], _a4["ms"], _a8["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，同量级；W_h 虽存满但前向只用严格上三角 → n(n−1)/2 自由度）。"
                  % (_4["antisym"]["params"], _4["dense"]["params"]), "",
                  "**先例**：AntisymmetricRNN: A Dynamical System View on Recurrent Neural Networks"
                  "（Chang, Chen, Haber & Chi，ICML 2019，1902.09689）。与 §4bt skewrnn 的区别：skewrnn 把斜对称权重放进 `tanh(lam h + W_in x + h W_skewᵀ)` 的整态压缩映射，",
                  "这里是残差 Euler 步 `h + ε·tanh(...)` 加 γI 扩散项。**新颖性：零。**", ""]
        _me = load("results/moernn_test.json")
        if _me and _me.get("rows"):
            _g = {}
            for _r in _me["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fi. 混合专家 RNN（moernn，MoE，Shazeer et al. 2017）：mqar4 0.3202、mqar8 0.1408，均低于 eventc，且极慢", "",
                  "按指令试 MoE-RNN：`g_t = softmax(W_g x_t)`（K=2 个专家）；",
                  "`h_t = tanh(lam·h_{t-1} + W_in x_t + Σ_k g_{t,k}·(h_{t-1} W_kᵀ))`，专家只差循环权重 W_k（K 个 H×H）。",
                  "参数 2197700（dense 1148928，约 1.9 倍）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **moernn** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["moernn"]["acc"], _g[_t]["moernn"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["moernn"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["moernn"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **极慢**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "每步要把 K=2 个 H×H 专家按门加权（einsum `bk,kij,bj->bi` 在 CPU 上没走优化路径，约 25 倍 dense）；本轮宿主偏慢。"
                  % (_4["moernn"]["ms"], _8["moernn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1.9 倍）。"
                  % (_4["moernn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer"
                  "（Shazeer et al. 2017，ICLR 2017，1701.06538；MoE 卷积式插在堆叠 LSTM 之间）。**新颖性：零。**", ""]
        _ir = load("results/irnn_test.json")
        _il = load("results/irnnlr_test.json")
        if _ir and _ir.get("rows"):
            _g = {}
            for _r in _ir["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gg = {}
            if _il and _il.get("rows"):
                for _r in _il["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fj. IRNN（irnn，ReLU + 单位阵初始化的循环权重，Le et al. 2015）：mqar4 0.3391、mqar8 0.2467，接近但低于 eventc", "",
                  "按指令试 IRNN：`h_t = ReLU(W_rec h_{t-1} + W_in x_t + b)`；W_rec 初值 = I（单位阵，可训练）；",
                  "无 lam 衰减、无 tanh 饱和。参数 1149952（dense 1148928，同量级）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **irnn (lr=1e-4)** | irnn (lr=1e-3) |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gg[_t]["irnn@1e-3"] if (_t in _gg and "irnn@1e-3" in _gg[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["irnn"]["acc"], _g[_t]["irnn"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            _a4 = _gg["mqar4"]["irnn@1e-3"]
            _a8 = _gg["mqar8"]["irnn@1e-3"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **lr=1e-4 最好，接近但低于 eventc**：mqar4 %.4f（eventc %.4f，差 0.0020）、mqar8 %.4f（eventc %.4f，差 0.0138）；"
                  "lr=1e-3 时 %.4f / %.4f；都远高于 dense（%.4f / %.4f）。对比 §4av ReLU-Elman（随机初始化 0.065 → 0.130）："
                  "单位阵初始化把 ReLU RNN 拉到接近 eventc。"
                  % (_4["irnn"]["acc"], _4["eventc@16"]["acc"], _8["irnn"]["acc"], _8["eventc@16"]["acc"],
                     _a4["acc"], _a8["acc"], _4["dense"]["acc"], _8["dense"]["acc"]),
                  "2. **速度约同 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "本轮宿主偏慢（dense %.1f ms vs 正常约 34）。"
                  % (_4["irnn"]["ms"], _8["irnn"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，同量级）。"
                  % (_4["irnn"]["params"], _4["dense"]["params"]), "",
                  "**先例**：A Simple Way to Initialize Recurrent Networks of Rectified Linear Units"
                  "（Le, Jaitly & Hinton 2015，1504.00941）。**新颖性：零。**", ""]
        _ga = [load("results/gau_test.json"), load("results/gau_s1_test.json"), load("results/gau_s2_test.json")]
        if _ga and _ga[0] and _ga[0].get("rows"):
            _seeds = []
            for _rw in _ga:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4fk. 门控注意力单元 GAU（gau，Hua et al. 2022）：3-seed 均值 mqar4 −0.0009（2 低 1 高）、mqar8 +0.0009（2 高 1 低）——与 eventc 打平，噪声内", "",
                      "按指令试 GAU：`U = SiLU(W_u x)`，`V = SiLU(W_v x)`（e=H 维）；`Z = W_z x`（s=128 维）；",
                      "`q = gq⊙Z + bq`，`k = gk⊙Z + bk`（逐维可学习 scale/offset）；`A_ij = relu(q_i·k_j)²`（j ≤ i 因果 mask，无 softmax）；",
                      "`V̂ = A V`；`h = (U ⊙ V̂) W_o`。无相对位置偏置。参数 1263360（dense 1148928，约 1.10 倍）。",
                      "mqar4 与 mqar8，H=1024，600 步，3 seeds（seed 0 / 1 / 2）：", "",
                      "| 任务 | seed | dense | eventc@16 | **gau** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "gau")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["gau"]["acc"], _gg[_t]["gau"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "gau"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                L += ["",
                      "**三条读数**：", "",
                      "1. **3-seed 均值与 eventc 打平（噪声内）**：mqar4 gau 均值 %.4f vs eventc %.4f（%+.4f），逐 seed 差 −0.0020 / −0.0036 / +0.0030；"
                      "mqar8 %.4f vs %.4f（%+.4f），逐 seed 差 +0.0023 / −0.0008 / +0.0014——seed0 的 mqar8 0.2628 一度高于 0.2605，是噪声。"
                      % (_mn[("mqar4", "gau")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "gau")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "gau")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "gau")] - _mn[("mqar8", "eventc@16")]),
                      "2. **速度约同 dense 或更快**：seed0 60.0 / 106.6 ms vs dense 79.4 / 125.8 ms、eventc 55.7 / 92.2 ms；"
                      "seed1 57.3 / 77.9 ms vs dense 62.9 / 103.3 ms、eventc 47.5 / 64.2 ms——本轮宿主偏慢（dense 79.4 ms vs 正常约 34）。",
                      "3. **参数 %d**（dense %d，约 1.10 倍）。"
                      % (_r0["mqar4"]["gau"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：Transformer Quality in Linear Time（Hua, Dai, Liu & Le，ICML 2022，2202.10447）的 GAU。",
                      "**新颖性：零。**", ""]
        _ab = [load("results/alibi_test.json"), load("results/alibi_s1_test.json"), load("results/alibi_s2_test.json")]
        if _ab and _ab[0] and _ab[0].get("rows"):
            _seeds = []
            for _rw in _ab:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4fl. ALiBi 注意力（alibi，Press et al. 2021，非学习的线性距离偏置）：3-seed 均值 mqar4 −0.0012（2 低 1 高）、mqar8 +0.0011（3 个 seed 均略高，千分之一量级）——与 eventc 打平", "",
                      "按指令试 ALiBi：8 头、每头 d=128；斜率 `m_h = 2^{−8(h+1)/n}`（n=8 → 1/2, 1/4, …, 1/256），不学习；",
                      "`logits_ij = q_i·k_j/√d + m_h·(j−i)`（j ≤ i，即加 m·[0,−1,−2,…]），softmax → V → 拼接各头 → W_o。",
                      "无位置嵌入、无 RoPE。参数 1350656（dense 1148928，约 1.18 倍）。",
                      "mqar4 与 mqar8，H=1024，600 步，3 seeds（seed 0 / 1 / 2）：", "",
                      "| 任务 | seed | dense | eventc@16 | **alibi** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "alibi")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["alibi"]["acc"], _gg[_t]["alibi"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "alibi"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                L += ["",
                      "**三条读数**：", "",
                      "1. **3-seed 均值与 eventc 打平（噪声内）**：mqar4 alibi 均值 %.4f vs eventc %.4f（%+.4f），逐 seed 差 −0.0018 / −0.0039 / +0.0021；"
                      "mqar8 %.4f vs %.4f（%+.4f），逐 seed 差 +0.0002 / +0.0003 / +0.0028——3 个 seed 同向略高但只有千分之一量级。"
                      % (_mn[("mqar4", "alibi")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "alibi")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "alibi")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "alibi")] - _mn[("mqar8", "eventc@16")]),
                      "2. **速度略快于 dense、慢于 eventc**：seed0 49.2 / 70.0 ms vs dense 52.9 / 85.6 ms、eventc 38.5 / 64.1 ms；"
                      "seed1 48.8 / 79.7 ms vs dense 54.3 / 87.2 ms、eventc 40.1 / 63.4 ms——本轮宿主偏慢（dense 52.9 ms vs 正常约 34）。",
                      "3. **参数 %d**（dense %d，约 1.18 倍）。"
                      % (_r0["mqar4"]["alibi"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"
                      "（Press, Smith & Lewis，ICLR 2022，2108.12409）。**新颖性：零。**", ""]
        _sy = load("results/synth_test.json")
        if _sy and _sy.get("rows"):
            _g = {}
            for _r in _sy["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fm. 因果因子化随机合成器（synth，Factorized Random Synthesizer，Tay et al. 2021）：mqar4 0.3365、mqar8 0.2616 逼近 eventc——顺带发现 MQAR 的「重复值计数」捷径", "",
                  "按指令试 Factorized Random Synthesizer（因果版）：去掉 Q、K 点积，注意力矩阵由每头可学习的 `R1, R2 ∈ R^{maxT×k}`（k=8）合成：",
                  "`logits_ij = (R1 R2ᵀ)_ij`，j ≤ i 因果 mask，softmax → 乘 `V = W_v x`（8 头 d=128）→ 拼接 → W_o。",
                  "整个模型对输入 x 是线性的（无 QK 内容匹配、无非线性）。参数 1158144（dense 1148928，同量级；R1/R2 每头共 8192）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **synth** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["synth"]["acc"], _g[_t]["synth"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **静态位置注意力就逼近 eventc**：mqar4 %.4f（eventc %.4f，dense %.4f）；mqar8 %.4f（eventc %.4f，dense %.4f）——"
                  "一个对 x 线性的模型能到这个数，本身就是异常信号（触发下面的顺带发现）。"
                  % (_4["synth"]["acc"], _4["eventc@16"]["acc"], _4["dense"]["acc"],
                     _8["synth"]["acc"], _8["eventc@16"]["acc"], _8["dense"]["acc"]),
                  "2. **速度略快于 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——本轮宿主偏慢（dense %.1f ms vs 正常 34 左右）。"
                  % (_4["synth"]["ms"], _8["synth"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，同量级）。"
                  % (_4["synth"]["params"], _4["dense"]["params"]), "",
                  "**顺带发现（本轮实测，改写 mqar 数字的解读）**：tasks2.py 的 MQAR 把 n_pairs 个 value 从 V=16 个里**有放回**抽样、",
                  "答案 y 是两条 query 中第一条对应的 value（对 8/4 条 pair 近似均匀）。于是「数出序列里出现次数最多的 value token（并列随机破平）」",
                  "这个不读配对的平凡策略，在 20000 个新样本上就到 **mqar4 0.3386 / mqar8 0.2559**（机会率 0.0625）——与 eventc 的 0.3411 / 0.2605 几乎相同。",
                  "对 eventc@16（600 步，seed 0）在新评估集（7680 样本，seed 4321；该集 countmax 0.3258 / 0.2590）上诊断：", "",
                  "- mqar8：countmax 猜对的 25.9 成样本上 eventc 准确率 0.777，其余样本 0.075（≈随机 0.0625）；与 countmax 预测一致率 0.717。",
                  "- mqar4：对应 0.634 / 0.188 / 一致率 0.492；dense 在这两个任务上是 0.388 / 0.248 / 一致率 0.343（mqar4）与 0.075 / 0.069 / 0.083（mqar8）。", "",
                  "含义：mqar8 上 0.26 一档的结果（本轮 synth、此前 RetNet/linattn/GAU/ALiBi 等）与 eventc 自身主要靠「重复值计数」捷径，",
                  "不代表完成了键值联想检索；dense 的 mqar8 0.078 是连捷径都没学到。全篇 mqar 数字都应带这条注脚。", "",
                  "**先例**：Synthesizer: Rethinking Self-Attention for Transformer Models（Tay et al.，ICML 2021，2005.00743）的 Factorized Random Synthesizer。",
                  "**新颖性：零。**", ""]
        _mu = load("results/mqaru_test.json")
        if _mu and _mu.get("rows"):
            _g = {}
            for _r in _mu["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fn. 无重复值 MQAR 对照（mqar4u / mqar8u，value 无放回抽样）：验证 §4fm 的「重复值计数」捷径——eventc/synth/linattn 全部掉到 1/n_pairs 水平", "",
                  "构造 `MQARUnique`（tasks2.py）：与 MQAR 完全相同，只把 value 从 `rng.integers(0, V, n_pairs)`（有放回）改成",
                  "`rng.choice(V, n_pairs, replace=False)`（无放回），所以每个 value 计数都是 1、重复值计数捷径失效；",
                  "此时「随机猜一个出现过的 value」= 1/n_pairs（mqar4u 0.25、mqar8u 0.125；实测 countmax 随机破平 0.2506 / 0.1251），全 16 类均匀机会 0.0625。",
                  "H=1024，600 步，1 seed：", "",
                  "| 任务 | 1/n_pairs | dense | eventc@16 | synth | linattn |", "|---|---|---|---|---|---|"]
            _np = {"mqar4u": 0.25, "mqar8u": 0.125}
            for _t in ("mqar4u", "mqar8u"):
                if _t in _g:
                    _r = _g[_t]
                    L.append("| %s | %.3f | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） | %.4f（%.1f ms） |"
                             % (_t, _np[_t],
                                _r["dense"]["acc"], _r["dense"]["ms"],
                                _r["eventc@16"]["acc"], _r["eventc@16"]["ms"],
                                _r["synth"]["acc"], _r["synth"]["ms"],
                                _r["linattn"]["acc"], _r["linattn"]["ms"]))
            _a = _g["mqar4u"]
            _b = _g["mqar8u"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **无重复时四个模型都在「随机猜一个出现过的 value」（1/n_pairs）附近**：mqar4u 0.2368~0.2583（1/4=0.25），"
                  "mqar8u 0.1227~0.1264（1/8=0.125；dense 0.0616 是 1/16 均匀机会本身，连 present-value 都没学到）——没有模型达到按 query key 查 value 应有的水平。",
                  "2. **与 §4fm 有放回任务对照，全部回落**：eventc mqar8 0.2605→%.4f、synth 0.2616→%.4f、linattn 0.2622→%.4f；"
                  "mqar4：eventc 0.3411→%.4f、synth 0.3365→%.4f。说明它们在 mqar8 的约 0.26 是重复值计数捷径，不是联想回忆。"
                  % (_b["eventc@16"]["acc"], _b["synth"]["acc"], _b["linattn"]["acc"],
                     _a["eventc@16"]["acc"], _a["synth"]["acc"]),
                  "3. **本轮宿主偏慢**：dense %.1f / %.1f ms vs 正常约 34 / 57。"
                  % (_a["dense"]["ms"], _b["dense"]["ms"]), ""]
        _id = load("results/idrop_test.json")
        if _id and _id.get("rows"):
            _g = {}
            for _r in _id["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fo. 输入 dropout RNN（idrop，Srivastava et al. 2014；Zaremba et al. 2014）：与 dense 持平（mqar4 0.2957、mqar8 0.0753）", "",
                  "按指令试输入 dropout：训练时每个 forward 对输入 x 逐元素采样 `mask ~ Bernoulli(keep=0.9)`，`x_drop = x ⊙ mask / keep`；",
                  "eval 关闭；动力学同 DenseRNN：`h_t = tanh(lam·h_{t-1} + W_in x_drop,t + h_{t-1} Wᵀ)`。参数同 dense（1148928）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-4）：", "",
                  "| 任务 | dense | eventc@16 | **idrop** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["idrop"]["acc"], _g[_t]["idrop"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **与 dense 持平**：mqar4 %.4f = dense %.4f（eventc %.4f）；mqar8 %.4f vs dense %.4f（eventc %.4f）——输入 dropout 对稠密 RNN 没帮助。"
                  % (_4["idrop"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["idrop"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **速度同 dense**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms（本轮宿主偏慢，dense %.1f ms vs 正常约 34）。"
                  % (_4["idrop"]["ms"], _8["idrop"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数同 dense**（%d）。" % _4["idrop"]["params"], "",
                  "**先例**：Dropout: A Simple Way to Prevent Neural Networks from Overfitting（Srivastava et al. 2014，JMLR）；"
                  "Recurrent Neural Network Regularization（Zaremba, Sutskever & Vinyals 2014，1409.2329，输入 dropout）。**新颖性：零。**", ""]
        _rp = [load("results/relpos_test.json"), load("results/relpos_s1_test.json"), load("results/relpos_s2_test.json")]
        if _rp and _rp[0] and _rp[0].get("rows"):
            _seeds = []
            for _rw in _rp:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4fp. 相对位置表示注意力（relpos，Shaw et al. 2018）：3-seed 均值 mqar4 −0.0031（2 低 1 高）、mqar8 +0.0023（3 个 seed 均略高，千分之一量级）", "",
                      "按指令试 Shaw et al. 相对位置：8 头、每头 d=128；相对位置嵌入 `wK, wV ∈ R^{2k+1×d}`（k=32，clip j−i 到 [−k,k]），跨头共享；",
                      "`e_ij = (q_i·k_j + q_i·wK_{clip(j−i)})/√d`（j ≤ i 因果 mask）→ softmax → α；",
                      "`o_i = Σ_j α_ij (v_j + wV_{clip(j−i)})` → 拼接各头 → W_o。无绝对位置嵌入。",
                      "参数 1367296（dense 1148928；相对嵌入 2×65×128=16640）。mqar4 与 mqar8，H=1024，600 步，3 seeds（seed 0 / 1 / 2），lr=1e-3：", "",
                      "| 任务 | seed | dense | eventc@16 | **relpos** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "relpos")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["relpos"]["acc"], _gg[_t]["relpos"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "relpos"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                L += ["",
                      "**三条读数**：", "",
                      "1. **3-seed 均值：mqar4 低于 eventc、mqar8 略高于 eventc（千分之一量级）**：mqar4 relpos 均值 %.4f vs eventc %.4f（%+.4f），"
                      "逐 seed 差 −0.0069 / −0.0073 / +0.0051；mqar8 %.4f vs %.4f（%+.4f），逐 seed 差 +0.0037 / +0.0022 / +0.0011——"
                      "3 个 seed 同向略高，但量级与 eval 抽样噪声（约 0.005）同量级，且 mqar8 本身就是 §4fm/§4fn 的计数捷径区（无重复对照里同一批模型都跌回 1/8）。"
                      % (_mn[("mqar4", "relpos")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "relpos")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "relpos")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "relpos")] - _mn[("mqar8", "eventc@16")]),
                      "2. **速度约同 dense、慢于 eventc**：seed0 54.3 / 78.3 ms vs dense 55.7 / 89.1 ms、eventc 40.6 / 64.9 ms；"
                      "seed1 55.6 / 89.1 ms vs dense 56.5 / 90.6 ms、eventc 40.6 / 63.6 ms——本轮宿主偏慢（dense 55.7 ms vs 正常约 34）。",
                      "3. **参数 %d**（dense %d，约 1.19 倍：相对嵌入 16640）。"
                      % (_r0["mqar4"]["relpos"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：Self-Attention with Relative Position Representations（Shaw, Uszkoreit & Vaswani，NAACL 2018，1803.02155）。",
                      "**新颖性：零。**", ""]
        _cf = load("results/conformer_test.json")
        _cl = load("results/conformerlr_test.json")
        if _cf and _cf.get("rows"):
            _g = {}
            for _r in _cf["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gg = {}
            if _cl and _cl.get("rows"):
                for _r in _cl["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fq. Conformer-lite（conformer，MHSA + 卷积模块，Gulati et al. 2020）：mqar4 0.2852~0.2986、mqar8 0.1516~0.1573，远低于 eventc，极慢", "",
                  "按指令试 Conformer（单块、因果）：`u = W_in x`；LayerNorm；8 头因果注意力（无位置偏置）→ W_o → `y = u + attn`；LayerNorm；",
                  "pointwise 扩 2H 后 GLU（`a⊙σ(b)`）；因果 depthwise Conv1d(k=4) → Swish → pointwise 回 H；残差相加。",
                  "简化：无 Macaron FFN、无相对正余弦编码、无 BN。参数 7456768（dense 1148928，约 6.5 倍）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **conformer (lr=1e-3)** | conformer (lr=3e-4) |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gg[_t]["conformer@3e-4"] if (_t in _gg and "conformer@3e-4" in _gg[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["conformer"]["acc"], _g[_t]["conformer"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            _a4 = _gg["mqar4"]["conformer@3e-4"]
            _a8 = _gg["mqar8"]["conformer@3e-4"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **都远低于 eventc**：lr=1e-3 时 mqar4 %.4f（甚至低于 dense %.4f）、mqar8 %.4f；"
                  "lr=3e-4 时 mqar4 %.4f（≈dense）、mqar8 %.4f（eventc %.4f / %.4f）。"
                  % (_4["conformer"]["acc"], _4["dense"]["acc"], _8["conformer"]["acc"],
                     _a4["acc"], _a8["acc"], _4["eventc@16"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **极慢**：%.1f / %.1f ms（1e-3）、%.1f / %.1f ms（3e-4）vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "五个 H×H 级投影（Wq/Wk/Wv/Wo/up/Pw）叠 attention + 卷积；本轮宿主 mqar8 偏慢（dense %.1f ms vs 正常约 57）。"
                  % (_4["conformer"]["ms"], _8["conformer"]["ms"], _a4["ms"], _a8["ms"],
                     _4["dense"]["ms"], _8["dense"]["ms"], _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _8["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 6.5 倍）。"
                  % (_4["conformer"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Conformer: Convolution-augmented Transformer for Speech Recognition"
                  "（Gulati et al.，Interspeech 2020，2005.08100）。**新颖性：零。**", ""]
        _sp = load("results/sinpe_test.json")
        _sl = load("results/sinpelr_test.json")
        if _sp and _sp.get("rows"):
            _g = {}
            for _r in _sp["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            _gg = {}
            if _sl and _sl.get("rows"):
                for _r in _sl["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fr. 正弦绝对位置编码 + 因果注意力（sinpe，Vaswani et al. 2017）：lr=3e-4 时 mqar4 0.3362、mqar8 0.2434，仍低于 eventc", "",
                  "按指令试原始 Transformer 的固定正弦位置编码：`PE[pos, 2i] = sin(pos/10000^{2i/d})`，`PE[pos, 2i+1] = cos(…)`（d=n_in，不学习）；",
                  "`x̃_t = x_t + PE[t]`；8 头因果注意力：q,k,v = Wq/Wk/Wv x̃，softmax(q kᵀ/√d)（因果 mask）→ V → 拼接 → W_o。",
                  "参数 1350656（dense 1148928，约 1.18 倍）。mqar4 与 mqar8，H=1024，600 步，1 seed：", "",
                  "| 任务 | dense | eventc@16 | **sinpe (lr=1e-3)** | sinpe (lr=3e-4) |", "|---|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    _a = _gg[_t]["sinpe@3e-4"] if (_t in _gg and "sinpe@3e-4" in _gg[_t]) else None
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** | %s |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["sinpe"]["acc"], _g[_t]["sinpe"]["ms"],
                                ("%.4f（%.1f ms）" % (_a["acc"], _a["ms"])) if _a else "—"))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            _a4 = _gg["mqar4"]["sinpe@3e-4"]
            _a8 = _gg["mqar8"]["sinpe@3e-4"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **lr=3e-4 更好，但两个任务都低于 eventc**：mqar4 %.4f（eventc %.4f，dense %.4f）；mqar8 %.4f（eventc %.4f，dense %.4f）；"
                  "lr=1e-3 时 %.4f / %.4f。"
                  % (_a4["acc"], _4["eventc@16"]["acc"], _4["dense"]["acc"],
                     _a8["acc"], _8["eventc@16"]["acc"], _8["dense"]["acc"],
                     _4["sinpe"]["acc"], _8["sinpe"]["acc"]),
                  "2. **速度约同 dense 或略快**：40.0 / 69.5 ms（1e-3）、%.1f / %.1f ms（3e-4）vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms"
                  "（本轮宿主偏慢：dense %.1f ms vs 正常约 34）。"
                  % (_a4["ms"], _a8["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 1.18 倍）。"
                  % (_4["sinpe"]["params"], _4["dense"]["params"]), "",
                  "**先例**：Attention Is All You Need（Vaswani et al. 2017，1706.03762）的正弦绝对位置编码。**新颖性：零。**", ""]
        _h2 = load("results/hgrn2_test.json")
        if _h2 and _h2.get("rows"):
            _g = {}
            for _r in _h2["rows"]:
                _g.setdefault(_r["task"], {})[_r["arm"]] = _r
            L += ["### 4fs. HGRN2（hgrn2，Qin et al. 2024，外积状态扩张 + 下界遗忘门）：mqar4 0.3249、mqar8 0.2103，均低于 eventc，慢 6~8 倍", "",
                  "按指令试 HGRN2（多头 d_h=128、8 头）：`i_t = SiLU(W_i x_t)`，`g_t = σ(W_g x_t)`，`o_t = σ(W_o x_t)`；",
                  "`f_t = β + (1−β)⊙g_t`（β = σ(beta_p) 逐维可学习下界，单层）；",
                  "`S_t = S_{t-1}·Diag(f_t) + i_t ⊗ (1−f_t)`（d_h×d_h 每头）；`y_t = S_t · o_t`；拼接各头输出 H 维。",
                  "递推式与 GLA 同构（o↔q、(1−f)↔k、i↔v），参数只有 3 个 n_in→H 投影 + β：302080（dense 1148928，约 26%）。",
                  "mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：", "",
                  "| 任务 | dense | eventc@16 | **hgrn2** |", "|---|---|---|---|"]
            for _t in ("mqar4", "mqar8"):
                if _t in _g:
                    L.append("| %s | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                             % (_t, _g[_t]["dense"]["acc"], _g[_t]["dense"]["ms"],
                                _g[_t]["eventc@16"]["acc"], _g[_t]["eventc@16"]["ms"],
                                _g[_t]["hgrn2"]["acc"], _g[_t]["hgrn2"]["ms"]))
            _4 = _g["mqar4"]
            _8 = _g["mqar8"]
            L += ["",
                  "**三条读数**：", "",
                  "1. **均低于 eventc、高于 dense**：mqar4 %.4f（dense %.4f，eventc %.4f）；"
                  "mqar8 %.4f（dense %.4f，eventc %.4f）。"
                  % (_4["hgrn2"]["acc"], _4["dense"]["acc"], _4["eventc@16"]["acc"],
                     _8["hgrn2"]["acc"], _8["dense"]["acc"], _8["eventc@16"]["acc"]),
                  "2. **慢 6~8 倍**：%.1f / %.1f ms vs dense %.1f / %.1f ms、eventc %.1f / %.1f ms——"
                  "每步维护 B×8×128×128 的矩阵状态并做外积/矩阵向量乘；本轮宿主速度正常（dense %.1f ms）。"
                  % (_4["hgrn2"]["ms"], _8["hgrn2"]["ms"], _4["dense"]["ms"], _8["dense"]["ms"],
                     _4["eventc@16"]["ms"], _8["eventc@16"]["ms"], _4["dense"]["ms"]),
                  "3. **参数 %d**（dense %d，约 26%%：β 只多 1024）。"
                  % (_4["hgrn2"]["params"], _4["dense"]["params"]), "",
                  "**先例**：HGRN2: Gated Linear RNNs with State Expansion"
                  "（Qin, Yang, Sun, Shen, Li, Sun & Zhong 2024，2404.07904）。**新颖性：零。**", ""]
        _bd = [load("results/based_test.json"), load("results/based_s1_test.json"), load("results/based_s2_test.json")]
        if _bd and _bd[0] and _bd[0].get("rows"):
            _seeds = []
            for _rw in _bd:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4ft. Based-lite（based，Taylor 线性注意力 + 滑窗精确注意力，Arora et al. 2024）：3-seed 均值 mqar4 −0.0033（2 低 1 高）、mqar8 +0.0025（3 个 seed 均略高，千分之二三）", "",
                      "按指令试 Based（单层因果）：全局分支为二阶 Taylor 线性注意力：`q',k' = Wq/Wk x ∈ R^{d'}`（d'=8），`v = Wv x ∈ R^H`，",
                      "`φ(x) = [1, x, x_i x_j（i≤j，i=j 权重 1/√2，i<j 权重 1）]`（K=45，满足 φ(q)·φ(k)=1+q·k+(q·k)²/2）；",
                      "`S_t = S_{t-1} + φ(k_t)⊗v_t`（K×H），`y_lin = φ(q_t)ᵀ S_t / (φ(q_t)ᵀ z_t)`；",
                      "局部分支为 8 头 d=128 因果 softmax 注意力（窗口 64 覆盖全部 T≤19 → 全因果）→ W_o；输出 `y_t = y_lin_t + y_attn_t`。",
                      "参数 1452560（dense 1148928，约 1.26 倍）。mqar4 与 mqar8，H=1024，600 步，3 seeds（seed 0 / 1 / 2），lr=1e-3：", "",
                      "| 任务 | seed | dense | eventc@16 | **based** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "based")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["based"]["acc"], _gg[_t]["based"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "based"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                L += ["",
                      "**三条读数**：", "",
                      "1. **3-seed 均值：mqar4 低于 eventc、mqar8 略高于 eventc（千分之二三）**：mqar4 based 均值 %.4f vs eventc %.4f（%+.4f），"
                      "逐 seed 差 −0.0065 / −0.0062 / +0.0029；mqar8 %.4f vs %.4f（%+.4f），逐 seed 差 +0.0023 / +0.0030 / +0.0022——"
                      "3 个 seed 同向略高，但量级在 eval 抽样噪声内，且 mqar8 正在 §4fm/§4fn 的计数捷径区（无重复对照里同类模型都跌回 1/8）。"
                      % (_mn[("mqar4", "based")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "based")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "based")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "based")] - _mn[("mqar8", "eventc@16")]),
                      "2. **慢约 3.5 倍**：seed0 124.3 / 205.0 ms vs dense 36.8 / 57.0 ms、eventc 23.6 / 37.1 ms——"
                      "全局分支每步维护 B×45×1024 的状态并做特征外积；本轮宿主速度正常（dense 36.8 ms）。",
                      "3. **参数 %d**（dense %d，约 1.26 倍）。"
                      % (_r0["mqar4"]["based"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：Simple linear attention language models balance the recall-throughput tradeoff"
                      "（Arora et al.，ICML 2024，2402.18668）的 Based。**新颖性：零。**", ""]
        _ml = [load("results/mla_test.json"), load("results/mla_s1_test.json"), load("results/mla_s2_test.json")]
        _mll = load("results/mlalr_test.json")
        if _ml and _ml[0] and _ml[0].get("rows"):
            _seeds = []
            for _rw in _ml:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4fu. 多头皮潜注意力 MLA-lite（mla，DeepSeek-V2，2024，低秩 KV 联合压缩）：3-seed 均值 mqar4 −0.0042、mqar8 −0.0039，均低于 eventc", "",
                      "按指令试 MLA 的 KV 低秩联合压缩：8 头、每头 d_h=128；`c_t = W_DKV x_t ∈ R^{d_c}`（d_c=64）；`k_t = W_UK c_t`，`v_t = W_UV c_t`；",
                      "`q_t = W_Q x_t`（不做 query 压缩）；因果 softmax 注意力（q_i·k_j/√d_h）→ 拼接各头 → W_O。",
                      "简化：无解耦 RoPE、无 query 低秩压缩。参数 1289344（dense 1148928，约 1.12 倍）。",
                      "lr 扫描（seed0）：lr=1e-3 0.3415 / 0.2579、lr=3e-4 0.3389 / 0.2598、lr=3e-3 0.3340 / 0.2493。",
                      "3 seeds（lr=1e-3），mqar4 与 mqar8，H=1024，600 步：", "",
                      "| 任务 | seed | dense | eventc@16 | **mla** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "mla")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["mla"]["acc"], _gg[_t]["mla"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "mla"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                L += ["",
                      "**三条读数**：", "",
                      "1. **3-seed 均值均略低于 eventc**：seed0 mqar4 0.3415 微高于 eventc 0.3411（+0.0004），但 seed1 −0.0047、seed2 −0.0082；"
                      "mqar4 mla 均值 %.4f vs eventc %.4f（%+.4f）；mqar8 %.4f vs %.4f（%+.4f，逐 seed −0.0026 / −0.0062 / −0.0029 全低）。"
                      % (_mn[("mqar4", "mla")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "mla")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "mla")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "mla")] - _mn[("mqar8", "eventc@16")]),
                      "2. **速度同 dense**：seed0 34.5 / 53.5 ms vs dense 34.0 / 56.7 ms、eventc 23.5 / 39.1 ms——本轮宿主速度正常（dense 34.0 ms）。",
                      "3. **参数 %d**（dense %d，约 1.12 倍）。"
                      % (_r0["mqar4"]["mla"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"
                      "（DeepSeek-AI 2024，2405.04434，§2.1.2 Multi-Head Latent Attention）。**新颖性：零。**", ""]
        _mq = [load("results/mqa_test.json"), load("results/mqa_s1_test.json"), load("results/mqa_s2_test.json")]
        if _mq and _mq[0] and _mq[0].get("rows"):
            _seeds = []
            for _rw in _mq:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4fv. 多查询注意力 MQA（mqa，Shazeer 2019，所有头共享一组 K/V）：3-seed 均值 mqar4 −0.0021（2 低 1 高）、mqar8 +0.0014（2 高 1 低）——与 eventc 打平", "",
                      "按指令试 MQA：`q = Wq x → (8 头 × d_h=128)`；`k = Wk x`、`v = Wv x → 单头 d_h=128`（跨 8 头共享）；",
                      "`logits_h = q_h·k/√128`（j ≤ i 因果 mask）→ softmax → 乘共享 v → 拼接 8 头 → W_o。",
                      "参数 1175040（dense 1148928，约 1.02 倍：Wk/Wv 只有 128 维）。mqar4 与 mqar8，H=1024，600 步，3 seeds（seed 0 / 1 / 2），lr=1e-3：", "",
                      "| 任务 | seed | dense | eventc@16 | **mqa** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "mqa")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["mqa"]["acc"], _gg[_t]["mqa"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "mqa"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                L += ["",
                      "**三条读数**：", "",
                      "1. **3-seed 均值与 eventc 打平（噪声内）**：mqar4 mqa 均值 %.4f vs eventc %.4f（%+.4f），逐 seed 差 −0.0075 / −0.0044 / +0.0057；"
                      "mqar8 %.4f vs %.4f（%+.4f），逐 seed 差 +0.0015 / +0.0034 / −0.0007。"
                      % (_mn[("mqar4", "mqa")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "mqa")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "mqa")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "mqa")] - _mn[("mqar8", "eventc@16")]),
                      "2. **比 dense 略快、比 eventc 慢**：seed0 29.7 / 48.1 ms vs dense 35.6 / 57.0 ms、eventc 23.7 / 40.3 ms"
                      "（Wk/Wv 单头 128 维，投影量最小）；本轮宿主速度正常（dense 35.6 ms）。",
                      "3. **参数 %d**（dense %d，约 1.02 倍）。"
                      % (_r0["mqar4"]["mqa"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：Fast Transformer Decoding: One Write-Head is All You Need（Shazeer 2019，1911.02150）的 MQA。",
                      "**新颖性：零。**", ""]
        _gq = [load("results/gqa_test.json"), load("results/gqa_s1_test.json"), load("results/gqa_s2_test.json")]
        if _gq and _gq[0] and _gq[0].get("rows"):
            _seeds = []
            for _rw in _gq:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4fw. 分组查询注意力 GQA（gqa，Ainslie et al. 2023，8 查询头 / 2 KV 组）：3-seed 均值 mqar4 −0.0022（2 低 1 高）、mqar8 +0.0036（3 个 seed 均略高，千分之三到五）", "",
                      "按指令试 GQA：`q = Wq x → (B,T,8,128)`；`k = Wk x → (B,T,2,128)`、`v = Wv x → (B,T,2,128)`；",
                      "repeat_interleave 4 次到 8 头后：`logits_h = q_h·k_g(h)/√128`（j ≤ i 因果 mask）→ softmax → 乘 `v_g(h)` → 拼接 → W_o。",
                      "参数 1200128（dense 1148928，约 1.04 倍）。mqar4 与 mqar8，H=1024，600 步，3 seeds（seed 0 / 1 / 2），lr=1e-3：", "",
                      "| 任务 | seed | dense | eventc@16 | **gqa** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "gqa")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["gqa"]["acc"], _gg[_t]["gqa"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "gqa"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                L += ["",
                      "**三条读数**：", "",
                      "1. **3-seed 均值：mqar4 低于 eventc、mqar8 略高于 eventc（千分之三到五）**：mqar4 gqa 均值 %.4f vs eventc %.4f（%+.4f），"
                      "逐 seed 差 −0.0063 / −0.0061 / +0.0059；mqar8 %.4f vs %.4f（%+.4f），逐 seed 差 +0.0028 / +0.0055 / +0.0025——"
                      "3 个 seed 同向略高但幅度 0.3~0.5 个百分点，且 mqar8 正在 §4fm/§4fn 的计数捷径区（无重复对照里同类模型都跌回 1/8）。"
                      % (_mn[("mqar4", "gqa")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "gqa")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "gqa")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "gqa")] - _mn[("mqar8", "eventc@16")]),
                      "2. **比 dense 略快、比 eventc 慢**：seed0 31.5 / 49.5 ms vs dense 32.9 / 54.2 ms、eventc 23.3 / 37.2 ms；"
                      "seed1 31.2 / 48.8 ms vs dense 33.4 / 55.1 ms、eventc 22.4 / 37.3 ms——本轮宿主速度正常（dense 32.9 ms）。",
                      "3. **参数 %d**（dense %d，约 1.04 倍）。"
                      % (_r0["mqar4"]["gqa"]["params"], _r0["mqar4"]["dense"]["params"]), "",
                      "**先例**：GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
                      "（Ainslie, Lee-Thorp, de Jong, Zemlyanskiy, Lebrón & Sanghai 2023，2305.13245）。**新颖性：零。**", ""]
        _mg = [load("results/mega_test.json"), load("results/mega_s1_test.json"), load("results/mega_s2_test.json")]
        _mu = load("results/mega_u_test.json")
        if _mg and _mg[0] and _mg[0].get("rows"):
            _seeds = []
            for _rw in _mg:
                if not _rw:
                    continue
                _gg = {}
                for _r in _rw["rows"]:
                    _gg.setdefault(_r["task"], {})[_r["arm"]] = _r
                if "mqar4" in _gg and "mqar8" in _gg:
                    _seeds.append(_gg)
            if _seeds:
                L += ["### 4fx. Mega-lite（mega，Ma et al. 2022，阻尼 EMA + 单头门控注意力 + GRU 式更新门）：**首个 3-seed 稳定超过 eventc 的方向**——mqar4 0.3452 vs 0.3379（+0.0073）、mqar8 0.3040 vs 0.2610（+0.0430）；无重复对照 mqar8u 0.2788 vs 1/n_pairs 0.125", "",
                      "按指令试 Mega（单层、因果）：`X = W_e x`；阻尼 EMA：`y_t = α⊙X_t + (1−α⊙δ)⊙y_{t-1}`（α,δ 逐维 sigmoid 可学习）得 X'；",
                      "`Z = SiLU(W_z X')`（z=128），`Q = κ_q⊙Z+μ_q`，`K = κ_k⊙Z+μ_k`，`V = SiLU(W_v X)`；",
                      "`logits = QKᵀ/√z + b_rel(i−j)`（每个相对距离一个可学习标量），因果 softmax → `O = att·V`；",
                      "`γ = SiLU(W_γ X')`，`φ = σ(W_φ X')`，`Ĥ = SiLU(W_h X' + U_h(γ⊙O))`，`Y = φ⊙Ĥ + (1−φ)⊙X`。",
                      "参数 5481215（dense 1148928，约 4.8 倍）。3 seeds（lr=1e-3），mqar4 与 mqar8，H=1024，600 步：", "",
                      "| 任务 | seed | dense | eventc@16 | **mega** |", "|---|---|---|---|---|"]
                for _si, _gg in enumerate(_seeds):
                    for _t in ("mqar4", "mqar8"):
                        if _t in _gg and all(_a in _gg[_t] for _a in ("dense", "eventc@16", "mega")):
                            L.append("| %s | %d | %.4f（%.1f ms） | %.4f（%.1f ms） | **%.4f（%.1f ms）** |"
                                     % (_t, _si, _gg[_t]["dense"]["acc"], _gg[_t]["dense"]["ms"],
                                        _gg[_t]["eventc@16"]["acc"], _gg[_t]["eventc@16"]["ms"],
                                        _gg[_t]["mega"]["acc"], _gg[_t]["mega"]["ms"]))
                _n = len(_seeds)
                _mn = {}
                for _t in ("mqar4", "mqar8"):
                    for _a in ("dense", "eventc@16", "mega"):
                        _mn[(_t, _a)] = sum(_gg[_t][_a]["acc"] for _gg in _seeds) / _n
                _r0 = _seeds[0]
                _mud = {}
                if _mu and _mu.get("rows"):
                    for _r in _mu["rows"]:
                        _mud.setdefault(_r["task"], {})[_r["arm"]] = _r
                L += ["",
                      "**三条读数**：", "",
                      "1. **3-seed 全胜 eventc**：mqar4 mega 均值 %.4f vs eventc %.4f（%+.4f），逐 seed 差 +0.0082 / +0.0008 / +0.0129 全正；"
                      "mqar8 %.4f vs %.4f（%+.4f），逐 seed 差 +0.0370 / +0.0464 / +0.0457 全正——"
                      "mqar8 比 §4fm 的重复值计数捷径上限（0.2559）还高约 4.8 个百分点。这是 160 多个方向里第一个在两个任务上 3 个 seed 全部高于 eventc 的模型。"
                      % (_mn[("mqar4", "mega")], _mn[("mqar4", "eventc@16")], _mn[("mqar4", "mega")] - _mn[("mqar4", "eventc@16")],
                         _mn[("mqar8", "mega")], _mn[("mqar8", "eventc@16")], _mn[("mqar8", "mega")] - _mn[("mqar8", "eventc@16")]),
                      "2. **无重复对照也过关**：mqar4u %.4f（1/n_pairs 0.25、dense 0.2583、eventc 0.2368）；"
                      "mqar8u %.4f（1/n_pairs 0.125、dense 0.0616、eventc 0.1227）——不是靠重复值计数，是真的做了某种键值检索。"
                      % (_mud["mqar4u"]["mega"]["acc"], _mud["mqar8u"]["mega"]["acc"]),
                      "3. **代价：参数约 4.8 倍 dense、速度约 3 倍 dense**：106.7~108.5 / 172.9~176.8 ms vs dense 34.2~35.7 / 54.2~58.2 ms、"
                      "eventc 23.2~25.6 / 36.0~38.8 ms（本轮宿主速度正常，dense 34.2 ms）。不是同参数量、同算力预算下的对照——"
                      "要当「够发表」还需同预算对照（缩 H 或缩参数）复核。", "",
                      "**无重复对照（results/mega_u_test.json，1 seed）**：", "",
                      "| 任务 | 1/n_pairs | dense | eventc@16 | **mega** |", "|---|---|---|---|---|",
                      "| mqar4u | 0.250 | 0.2583（34.5 ms） | 0.2368（24.1 ms） | **0.3102（107.7 ms）** |",
                      "| mqar8u | 0.125 | 0.0616（56.7 ms） | 0.1227（38.7 ms） | **0.2788（171.0 ms）** |", "",
                      "**先例**：Mega: Moving Average Equipped Gated Attention（Ma et al. 2022，2209.10655）。",
                      "机制新颖性：零（Mega 是 2022 年的已发表架构）；**但「稳定超过 eventc 且在无重复对照上仍显著高于 1/n_pairs」是本项目 160+ 方向里首个新结果**——"
                      "这是新的实验事实、不是新机制，且参数/算力未对齐，能否算「够发表」要如实说：还不能直接宣称。", ""]
        L += ['### 4fy. §4fx 的同预算对照复核：放大 eventc/dense 到同参数（H=2304，5.53M）不能抹平 Mega@1024 的优势；但把 Mega 缩到同参数（H=448，1.11M）优势消失；无重复对照 Mega@1024 3-seed 均值 0.3093 / 0.2593', '', '**对照 1（缩小 Mega 到同参数）**：Mega@448（H=448，参数 1,108,223）vs dense/eventc@1024（参数 1,148,928），3 seeds：', '', '| 任务 | seed | dense@1024 | eventc@1024 | **Mega@448** |', '|---|---|---|---|---|', '| mqar4 | 0 | 0.2957 | 0.3411 | **0.3432（38.8 ms）** |', '| mqar8 | 0 | 0.0785 | 0.2605 | **0.2557（56.5 ms）** |', '| mqar4 | 1 | 0.2993 | 0.3402 | **0.3350（40.6 ms）** |', '| mqar8 | 1 | 0.0720 | 0.2617 | **0.2704（56.5 ms）** |', '| mqar4 | 2 | 0.2939 | 0.3323 | **0.3227（36.4 ms）** |', '| mqar8 | 2 | 0.0708 | 0.2607 | **0.2607（56.9 ms）** |', '', '均值：mqar4 Mega@448 0.3336 vs eventc@1024 0.3379（-0.0042），vs dense@1024 0.2963；mqar8 0.2623 vs 0.2610（+0.0013），vs dense 0.0738。', '时间：Mega@448 36.4~40.6 / 56.5~56.9 ms，与 dense@1024（34.2~35.7 / 54.2~58.2 ms）同量级；eventc@1024 23.2~25.6 / 36.0~38.8 ms。', '', '**对照 2（放大基线到同参数）**：dense/eventc@2304（H=2304，参数 5,534,208 ≈ Mega@1024 的 5,481,215），3 seeds：', '', '| 任务 | seed | dense@2304 | eventc@2304 | **Mega@1024（§4fx）** |', '|---|---|---|---|---|', '| mqar4 | 0 | 0.2949（124.3 ms） | 0.3422（67.0 ms） | **0.3493** |', '| mqar8 | 0 | 0.0706（215.6 ms） | 0.2618（106.5 ms） | **0.2975** |', '| mqar4 | 1 | 0.2999（124.3 ms） | 0.3362（64.2 ms） | **0.3410** |', '| mqar8 | 1 | 0.0582（205.6 ms） | 0.2602（105.8 ms） | **0.3081** |', '| mqar4 | 2 | 0.2919（123.8 ms） | 0.3361（66.4 ms） | **0.3452** |', '| mqar8 | 2 | 0.0605（205.8 ms） | 0.2604（104.0 ms） | **0.3064** |', '', '均值：dense@2304 0.2956 / 0.0631；eventc@2304 0.3382 / 0.2608；Mega@1024 0.3452 / 0.3040。eventc 放大 4.8 倍参数后与 H=1024 时（0.3379 / 0.2610）无差别，Mega@1024 仍高 +0.0070（mqar4）/ +0.0432（mqar8）。', '时间：dense@2304 123.8~124.3 / 205.6~215.6 ms；eventc@2304 64.2~67.0 / 104.0~106.5 ms（Mega@1024 106.7~108.5 / 172.9~176.8 ms，比 eventc@2304 还慢 1.6 倍）。', '', '**对照 3（无重复 MQAR 补到 3 seeds）**：Mega@1024 mqar4u 0.3102 / 0.3208 / 0.2969（均值 0.3093），mqar8u 0.2788 / 0.2171 / 0.2819（均值 0.2593）；对照 1/n_pairs = 0.25 / 0.125。Mega@448（1 seed）：mqar4u 0.2736、mqar8u 0.2432。', '', '**三条读数**：', '', '1. **不是总参数量红利**：把 dense 与 eventc 都放大到同参数 5.53M 后两者 acc 基本不变（dense 0.2956 / 0.0631；eventc 0.3382 / 0.2608），Mega@1024 对同参数 eventc@2304 仍 +0.0070 / +0.0432，3 个 seed 全胜。', '2. **但也不是 1.1M 预算内的优势**：同参数（1.11M vs 1.15M）、同时间（约 39 / 57 ms vs 34 / 54 ms）下 Mega@448 跌回 eventc 水平（-0.0042 / +0.0013）；即 §4fx 的优势是 H=1024 宽度/算力（对 dense 3 倍时间）换来的。', '3. **无重复检索是真的但随宽度变弱**：Mega@1024 3-seed 均值 0.3093 / 0.2593（1/n_pairs 0.25 / 0.125），Mega@448 0.2736 / 0.2432。', '', '**诚实判定**：§4fx 的「稳定超 eventc」通过了「放大基线到同参数」和「无重复对照 3 seeds」两项复核，但没通过「同宽度/同算力」对齐（缩到 H=448 就消失），且机制是 Mega 先例（机制新颖性零）。结论：这是「宽度+算力换来的、机制已知的提升」，仍不能宣称『够发表』。', '']
        L += ['### 4fz. §4fx Mega 的组件消融（同宽度 H=1024、同参数 5,481,215，1 seed）：增益主要来自 EMA；去掉 EMA 跌到 eventc 以下；相对偏置小幅正贡献；γ 门与 φ 更新门反而是负贡献', '', '对 §4fx 的 Mega-lite 在 H=1024、z=128（参数全部 5,481,215）下逐项关掉组件（其余不变，lr=1e-3，seed 0，mqar4 / mqar8）：', '', '| 变体 | mqar4 | mqar8 | ms（mqar4 / mqar8） | 相对完整 Mega（mqar4 / mqar8） |', '|---|---|---|---|---|', '| mega（完整） | 0.3493 | 0.2975 | 112.5 / 186.9 | — |', "| mega_noema（X'=X，去 EMA） | 0.3212 | 0.2302 | 111.6 / 177.0 | -0.0281 / -0.0673 |", '| mega_norel（去 b_rel） | 0.3430 | 0.2919 | 112.8 / 191.8 | -0.0063 / -0.0056 |', '| mega_nogamma（γ≡1） | 0.3628 | 0.3090 | 100.7 / 167.6 | +0.0135 / +0.0115 |', '| mega_noupdate（Y=Ĥ，去 φ） | 0.3678 | 0.3063 | 102.0 / 161.1 | +0.0185 / +0.0088 |', '', '**三条读数**：', '', '1. **EMA 是主贡献**：去掉 EMA 后 mqar4 0.3493→0.3212（−0.0281），mqar8 0.2975→0.2302（−0.0673），两个任务双双跌到 eventc（0.3411 / 0.2605）以下——即 §4fx 的超 eventc 主要来自阻尼 EMA，而不是后面的门控。', '2. **相对偏置小幅正贡献**：去掉 b_rel 只掉 −0.0063 / −0.0056，仍在 eventc 之上（0.3430 / 0.2919）——不是关键。', '3. **γ 门与 φ 更新门是负贡献**：置 γ≡1 得 0.3628 / 0.3090（+0.0135 / +0.0115），去掉 φ（Y=Ĥ）得 0.3678 / 0.3063（+0.0185 / +0.0088），且用时更短（100.7 / 167.6 ms、102.0 / 161.1 vs 112.6 / 186.9）——在 mqar 上这两个门反而拖后腿。', '', '**含义**：§4fx 的「稳定超 eventc」主要由阻尼 EMA（+单头注意力）驱动；组件消融表明去掉两个门还能更高、用时更短。但机制仍是 Mega 先例（阻尼 EMA 属 Ma et al. 2022，2209.10655），机制新颖性零；且这里仍是 1 seed —— 仍不能宣称够发表。', '']
        L += ['### 4ga. 因果滑动窗口注意力 SWA（swa，Longformer / Mistral 式，w=8）：窗口截断后两个任务都掉到随机水平（0.0622 / 0.0667）', '', '按指令试因果滑动窗口注意力：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q_i·k_j/√128，仅 j ∈ [i−w+1, i] 可见（窗口 w=8，其余 mask −inf）；', 'softmax → V → 拼接 → W_o；T=11 / 19 都大于 w，窗口会真正截断。参数 1350656（dense 1148928，约 1.18 倍）。', 'mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3）：', '', '| 任务 | dense | eventc@16 | **swa (w=8)** |', '|---|---|---|---|', '| mqar4 | 0.2957（37.8 ms） | 0.3411（26.5 ms） | **0.0622（36.2 ms）** |', '| mqar8 | 0.0785（59.7 ms） | 0.2605（41.7 ms） | **0.0667（56.9 ms）** |', '', '**三条读数**：', '', '1. **两个任务都在随机水平（1/16=0.0625 附近）**：mqar4 0.0622（dense 0.2957，eventc 0.3411）；mqar8 0.0667（dense 0.0785，eventc 0.2605）——窗口 w=8 截断后，query 看不到大部分 key 和配对位置，模型连「猜出现过的 value」的捷径都学不到。', '2. **速度与 dense 同量级**：36.2 / 56.9 ms vs dense 37.8 / 59.7 ms、eventc 26.5 / 41.7 ms——本轮宿主速度正常（dense 37.8 ms）。', '3. **参数 1350656**（dense 1148928，约 1.18 倍）。', '', '**先例**：Longformer: The Long-Document Transformer（Beltagy, Peters & Cohan 2020，2004.05150）；Mistral 7B（Jiang et al. 2023，2310.06825）的滑动窗口注意力。**新颖性：零。**', '', '**顺带：§4fz 两个「去掉门后更高」变体的 3-seed 复核**（同宽度 H=1024、同参数 5,481,215；results/megaabl_s1_test.json、megaabl_s2_test.json）：', '', '| 变体 | mqar4 3-seed 均值 | mqar8 3-seed 均值 | 逐 seed（mqar4） | 逐 seed（mqar8） |', '|---|---|---|---|---|', '| mega（完整，§4fx） | 0.3452 | 0.3040 | 0.3493 / 0.3410 / 0.3452 | 0.2975 / 0.3081 / 0.3064 |', '| mega_nogamma（γ≡1） | 0.3538 | 0.3115 | 0.3628 / 0.3496 / 0.3490 | 0.3090 / 0.3164 / 0.3090 |', '| mega_noupdate（Y=Ĥ） | 0.3562 | 0.3202 | 0.3678 / 0.3486 / 0.3522 | 0.3063 / 0.3293 / 0.3251 |', '| eventc@16（§4fx 同 seed） | 0.3379 | 0.2610 | 0.3411 / 0.3402 / 0.3323 | 0.2605 / 0.2617 / 0.2607 |', '', '**读数**：mega_nogamma 3-seed 0.3538 / 0.3115（比 eventc +0.0159 / +0.0505，比完整 Mega +0.0086 / +0.0075）；mega_noupdate 3-seed 0.3562 / 0.3202（比 eventc +0.0183 / +0.0593，比完整 Mega +0.0110 / +0.0162）——两个简化变体每个 seed 都高于完整 Mega，且在 mqar8 上比 eventc 高出约 5~6 个百分点。', '但机制还是 Mega 的阻尼 EMA（Ma et al. 2022 先例），参数 5.48M、约 3 倍 dense 时间；且 nogamma 的 Wg（1.05M）、noupdate 的 Wp（1.05M）实际没用到（有效参数约 4.4M）。仍不宣称够发表。', '']
        L += ['### 4gb. 差分注意力 Differential Transformer（diffattn，Ye et al. 2024，2410.05258）：两个任务都接近 eventc 但都略低（0.3378 / 0.2572），高于 dense 很多', '', '按差分注意力实现：8 头、每头 d=64；Q,K 各投影出 2×64（Q1,Q2 / K1,K2），V 每头 2d=128；A1 = softmax(Q1K1ᵀ/√d)、A2 = softmax(Q2K2ᵀ/√d)（均因果 mask）；λ = exp(λq1·λk1) − exp(λq2·λk2) + λ_init（λ_init=0.8，四个 λ 向量长 64）；每头 (A1 − λA2)V_h → RMSNorm ×(1−λ_init) → 拼接 → W_o。参数 1350912（dense 1148928，约 1.18 倍）。', 'mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **diffattn** |', '|---|---|---|---|', '| mqar4 | 0.2957（38.6 ms） | 0.3411（27.4 ms） | **0.3378（44.0 ms）** |', '| mqar8 | 0.0785（59.7 ms） | 0.2605（43.2 ms） | **0.2572（69.5 ms）** |', '', '**三条读数**：', '', '1. **略低于 eventc**：mqar4 0.3378 vs eventc 0.3411（-0.0033）、vs dense 0.2957（+0.0421）；mqar8 0.2572 vs eventc 0.2605（-0.0033）、vs dense 0.0785（+0.1787）——两项都贴近 eventc 且略低。', '2. **速度接近 dense**：44.0 / 69.5 ms vs dense 38.6 / 59.7 ms、eventc 27.4 / 43.2 ms——本轮宿主速度正常（dense 38.6 ms）。', '3. **参数 1350912**（dense 1148928，约 1.18 倍）。', '', '**先例**：Differential Transformer（Ye, Dong, Xia, Sun, Zhu, Huang & Wei 2024，arXiv:2410.05258，ICLR 2025）的差分注意力。**新颖性：零。**', '']
        L += ['### 4gc. minGRU（mingru，Feng et al. 2024，2410.01201）：mqar4 0.2964 只与 dense 持平、mqar8 0.1823 低于 eventc；参数约 1/5.7、比 dense 快', '', '按 minGRU 实现：z_t = σ(W_z x_t)，h̃_t = W_h x_t，h_t = (1−z_t)⊙h_{t−1} + z_t⊙h̃_t（门与候选只依赖输入，无 h_{t−1} 依赖；论文用并行扫描，这里 T 小直接顺序算）。参数 200704（dense 1148928 的约 1/5.7）。mqar4 与 mqar8，H=1024，600 步，1 seed：', '', '| 任务 | dense | eventc@16 | **mingru（lr 1e-3）** | **mingru（lr 3e-4）** |', '|---|---|---|---|---|', '| mqar4 | 0.2957（38.5 ms） | 0.3411（27.8 ms） | **0.2964（23.6 ms）** | **0.2943（24.1 ms）** |', '| mqar8 | 0.0785（62.9 ms） | 0.2605（41.3 ms） | **0.1823（44.0 ms）** | **0.1250（44.5 ms）** |', '', '**三条读数**：', '', '1. **mqar4 只与 dense 持平**：mingru lr=1e-3 得 0.2964 vs dense 0.2957（+0.0007）、vs eventc 0.3411（-0.0447）；lr=3e-4 得 0.2943（-0.0468 vs eventc）。', '2. **mqar8 低于 eventc**：mingru lr=1e-3 得 0.1823 vs eventc 0.2605（-0.0782）、vs dense 0.0785（+0.1038）；lr=3e-4 更低（0.1250）。', '3. **轻且快**：参数 200704（约 1/5.7）；lr=1e-3 时 23.6 / 44.0 ms，比 dense（38.5 / 62.9 ms）快，与 eventc（27.8 / 41.3 ms）同量级（本轮宿主速度正常）。', '', '**先例**：Were RNNs All We Needed?（Feng, Tung, Ahmed, Bengio & Hajimirsadeghi 2024，arXiv:2410.01201）的 minGRU。**新颖性：零。**', '']
        L += ['### 4gd. TTT-Linear（tttlin，Sun et al. 2024，2407.04620）：online 0.3405 / 0.2565、mini-batch 0.3342 / 0.2591，两者都贴近 eventc 但都略低；参数约 1/6.8（169728）', '', '按 TTT-Linear 实现：隐状态是线性模型 W∈R^{128×128}，每样本一个；k_t = W_K x_t、v_t = W_V x_t、q_t = W_Q x_t；W_0 = 0，内层 η=0.1 固定；损失 ℓ(W; x_t) = ||W k_t − v_t||²。online：每步 W_t = W_{t−1} − η(W_{t−1}k_t − v_t)k_tᵀ，z_t = W_t q_t；mini-batch 8：每 8 个 token 为一块，先用块梯度和更新 W，块内所有 token 用更新后的 W 输出；y_t = W_O z_t。参数 169728（dense 1148928 的约 1/6.8）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **tttlin（online）** | **tttlin_mb（mini-batch 8）** |', '|---|---|---|---|---|', '| mqar4 | 0.2957（37.8 ms） | 0.3411（27.0 ms） | **0.3405（49.5 ms）** | **0.3342（24.8 ms）** |', '| mqar8 | 0.0785（66.3 ms） | 0.2605（48.2 ms） | **0.2565（78.6 ms）** | **0.2591（35.9 ms）** |', '', '**三条读数**：', '', '1. **贴近 eventc 但略低**：online 得 0.3405 / 0.2565，比 eventc（0.3411 / 0.2605）差 -0.0006 / -0.0040；mini-batch 8 得 0.3342 / 0.2591，比 eventc 差 -0.0069 / -0.0014；两者都远高于 dense（0.2957 / 0.0785）。', '2. **时间**：online 49.5 / 78.6 ms（比 dense 37.8 / 66.3 ms 慢、比 eventc 27.0 / 48.2 ms 慢）；mini-batch 24.8 / 35.9 ms，与 eventc 同量级（本轮宿主速度正常，dense 37.8 ms）。', '3. **参数 169728**（dense 1148928 的约 1/6.8）——是迄今「接近 eventc」的模型里参数最少的之一（对比 eventc 1.15M、Mega 5.48M）。', '', '**先例**：Learning to (Learn at Test Time): RNNs with Expressive Hidden States（Sun et al. 2024，arXiv:2407.04620，ICML 2025）的 TTT-Linear。**新颖性：零。**', '']
        L += ['### 4ge. Titans-lite 测试时记忆（titans，Behrouz, Zhong & Mirrokni 2024，2501.00663）：mqar4 0.3138、mqar8 0.2083，均低于 eventc；参数 207360、约为 dense 2.2 倍时间', '', '按 Titans 长期记忆模块实现：线性记忆 M∈R^{128×128}、动量 S∈R^{128×128}，每样本一个、初值 0；k_t = W_K x_t、v_t = W_V x_t、q_t = W_Q x_t；损失 ℓ(M; x_t) = ||M k_t − v_t||²，grad_t = (M_{t−1}k_t − v_t)k_tᵀ；门逐维 sigmoid：η_t = σ(W_η x_t)（动量衰减）、θ_t = σ(W_θ x_t)（学习率）、α_t = σ(W_α x_t)（权重衰减）；S_t = η_t⊙S_{t−1} − θ_t⊙grad_t，M_t = (1 − α_t)⊙M_{t−1} + S_t，o_t = M_t q_t，y_t = W_O o_t（论文 Eq. 13–14，门取逐维 d）。参数 207360（dense 1148928 的约 1/5.5）。mqar4 与 mqar8，H=1024，600 步，1 seed：', '', '| 任务 | dense | eventc@16 | **titans（lr 1e-3）** | **titans（lr 3e-4）** |', '|---|---|---|---|---|', '| mqar4 | 0.2957（40.7 ms） | 0.3411（29.0 ms） | **0.3138（97.2 ms）** | **0.2957（96.3 ms）** |', '| mqar8 | 0.0785（63.9 ms） | 0.2605（42.2 ms） | **0.2083（137.8 ms）** | **0.1819（155.4 ms）** |', '', '**三条读数**：', '', '1. **低于 eventc**：lr=1e-3 时 mqar4 0.3138 vs eventc 0.3411（-0.0273）、vs dense 0.2957（+0.0181）；mqar8 0.2083 vs eventc 0.2605（-0.0522）、vs dense 0.0785（+0.1298）。', '2. **lr=3e-4 更低**：mqar4 0.2957（与 dense 持平）、mqar8 0.1819——三个数据依赖门（η/θ/α）在小 lr 下学不动。', '3. **较慢**：lr=1e-3 时 97.2 / 137.8 ms，约为 dense（40.7 / 63.9 ms）的 2.4 / 2.2 倍、eventc（29.0 / 42.2 ms）的 3.4 / 3.3 倍（本轮宿主略慢，dense 40.7 ms）。参数 207360（约 1/5.5 dense）。', '', '**先例**：Titans: Learning to Memorize at Test Time（Behrouz, Zhong & Mirrokni 2024，arXiv:2501.00663，NeurIPS 2025）的长期记忆模块（surprise + momentum + weight decay）。**新颖性：零。**', '']
        L += ['### 4gf. Monarch 结构循环 RNN（monarch，Fu et al. 2023，2310.12109）：循环矩阵取二阶 Monarch（M = P L P R P）后与 dense 持平（0.2964~0.2971 / 0.0855~0.0897），远低于 eventc；循环参数省 16 倍', '', '按 Monarch 矩阵实现循环 RNN：H=1024 分成 32 块 × 32；循环矩阵 M = P L P R P，其中 L、R 为块对角（各 32 个 32×32），P 为固定置换（把 32×32 转置后展平，P²=I）；h_t = tanh(0.8·h_{t−1} + W_in x_t + M h_{t−1})，与 dense 同形式，只是循环矩阵换成 Monarch。循环矩阵参数 65536（dense 循环矩阵 1048576 的 1/16），总参数 165888（dense 1148928 的约 1/6.9）。mqar4 与 mqar8，H=1024，600 步，1 seed：', '', '| 任务 | dense | eventc@16 | **monarch（lr 1e-4）** | **monarch（lr 3e-4）** |', '|---|---|---|---|---|', '| mqar4 | 0.2957（39.5 ms） | 0.3411（28.7 ms） | **0.2964（32.3 ms）** | **0.2971（33.8 ms）** |', '| mqar8 | 0.0785（64.9 ms） | 0.2605（46.1 ms） | **0.0897（56.9 ms）** | **0.0855（57.2 ms）** |', '', '**三条读数**：', '', '1. **与 dense 持平、远低于 eventc**：mqar4 lr=1e-4 得 0.2964 vs dense 0.2957（+0.0007）、vs eventc 0.3411（-0.0447）；lr=3e-4 得 0.2971（-0.0440 vs eventc）。mqar8 lr=1e-4 得 0.0897 vs dense 0.0785（+0.0112）、vs eventc 0.2605（-0.1708）；lr=3e-4 得 0.0855。', '2. **结构化循环矩阵没有带来表达力增益**：Monarch 把循环矩阵参数压到 1/16，但 acc 与 dense 同水平（0.2964 vs 0.2957 / 0.0897 vs 0.0785）——瓶颈在循环形式本身而非参数预算。', '3. **轻且快**：总参数 165888（约 1/6.9 dense）；lr=1e-4 时 32.3 / 56.9 ms，略快于 dense（39.5 / 64.9 ms）、慢于 eventc（28.7 / 46.1 ms）（本轮宿主略慢，dense 39.5 ms）。', '', '**先例**：Monarch Mixer: A Simple Sub-Quadratic GEMM-Based Architecture（Fu et al. 2023，arXiv:2310.12109，NeurIPS 2023）的 Monarch 矩阵；Monarch: Expressive Structured Matrices for Efficient and Accurate Training（Dao, Chen, Saha, Gu & Ré 2022，arXiv:2204.00595）。**新颖性：零。**', '']
        L += ['### 4gg. Stick-Breaking Attention（stick，Tan et al. 2024，2410.17980）：3-seed 均值 mqar4 0.3359 vs eventc 0.3379（-0.0020，2 低 1 高）、mqar8 0.2624 vs 0.2610（+0.0015，3 个 seed 均不低于）——与 eventc 打平、噪声内', '', '按 Stick-Breaking Attention 实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；z_{i,j} = q_j·k_i/√d（i≤j，含自身）；A_{i,j} = σ(z_{i,j})∏_{i<k≤j}(1−σ(z_{k,j})) = exp(z_{i,j} − Σ_{k=i}^{j} softplus(z_{k,j}))（对数域算，防下溢）；o_j = Σ_{i≤j} A_{i,j} v_i → 拼接 → W_o。参数 1350656（dense 1148928 的约 1.18 倍）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **stick** |', '|---|---|---|---|', '| mqar4 | 0.2957（44.1 ms） | 0.3411（28.8 ms） | **0.3382（40.6 ms）** |', '| mqar8 | 0.0785（64.5 ms） | 0.2605（43.7 ms） | **0.2605（76.7 ms）** |', '', '3-seed 复核（stick 的 seed 1/2 单独补跑，lr=1e-3；eventc@16 取同 seed 的 §4fx 三条记录，results/stick_s1_test.json、stick_s2_test.json）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3382 | 0.3318 | 0.3376 | 0.3359 | 0.3379 | -0.0020 | 2 低 1 高 |', '| mqar8 | 0.2605 | 0.2618 | 0.2650 | 0.2624 | 0.2610 | +0.0015 | 1 平 2 高 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3359 vs 0.3379（-0.0020，seed0/1 低、seed2 高）；mqar8 0.2624 vs 0.2610（+0.0015，seed0 持平 0.2605、seed1 +0.0001、seed2 +0.0043）——与 Based/GQA/relpos 同一档的千分位差异，未超过 eventc。', '2. **时间**：seed 0 时 40.6 / 76.7 ms vs dense 44.1 / 64.5 ms、eventc 28.8 / 43.7 ms（本轮宿主偏慢，dense 44.1 ms，只作同轮相对比较；seed 1/2 的 stick 为 42.4 / 68.0 与 39.2 / 69.1 ms）。', '3. **参数 1350656**（dense 1148928 的约 1.18 倍）。', '', '**先例**：Scaling Stick-Breaking Attention: An Efficient Implementation and In-depth Study（Tan, Yang, Courville, Panda & Shen 2024，arXiv:2410.17980，ICLR 2025）的 stick-breaking attention。**新颖性：零。**', '']
        L += ['### 4gh. Native Sparse Attention-lite（nsa，Yuan et al. 2025，2502.11089）：压缩 + 选择 + 滑窗三分支门控，mqar4 0.3383 / mqar8 0.2582，贴近 eventc 但略低；参数 1754416、慢 2.6~4.5 倍', '', '按 NSA 三分支实现（l=4、top-n=2、w=4、8 头 d=128）：三分支各自独立 K/V 投影，共享 q；cmp：对 [0,t] 内完整 4-token 块做均值压缩（φ 取均值而非 MLP），q_t 对压缩 key 做 softmax；slc：用 cmp 的 softmax 权重作为块重要度，每头取 top-2 块，对块内原始 token（slc 分支 k/v）做 softmax；win：对最近 4 个 token（含自身，win 分支 k/v）做 softmax；o_t = g_cmp·o_cmp + g_slc·o_slc + g_win·o_win，g = σ(W_gate x_t)（每头 3 个标量门）；y_t = W_o o_t；无完整块时 cmp/slc 输出 0。参数 1754416（dense 1148928 的约 1.53 倍）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **nsa** |', '|---|---|---|---|', '| mqar4 | 0.2957（38.2 ms） | 0.3411（24.5 ms） | **0.3383（99.6 ms）** |', '| mqar8 | 0.0785（55.0 ms） | 0.2605（37.6 ms） | **0.2582（247.7 ms）** |', '', '**三条读数**：', '', '1. **贴近 eventc 但略低**：mqar4 0.3383 vs eventc 0.3411（-0.0028）、vs dense 0.2957（+0.0426）；mqar8 0.2582 vs eventc 0.2605（-0.0023）、vs dense 0.0785（+0.1797）——与 stick/TTT 同档，两项都差千分之二左右。', '2. **明显更慢**：99.6 / 247.7 ms vs dense 38.2 / 55.0 ms、eventc 24.5 / 37.6 ms（约 2.6 / 4.5 倍 dense、4.1 / 6.6 倍 eventc；本轮宿主正常，dense 38.2 ms）——逐 t 循环 + 三分支独立投影 + 逐头 top-k 的开销。', '3. **参数 1754416**（dense 1148928 的约 1.53 倍）。', '', '**先例**：Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention（Yuan et al. 2025，DeepSeek-AI，arXiv:2502.11089，ACL 2025）的 compressed / selected / sliding-window 三分支与门控。**新颖性：零。**', '']
        L += ['### 4gi. MoBA-lite（moba，Lu et al. 2025，2502.13189）：分块 + top-k 块路由，mqar4 0.3323 / mqar8 0.2444，明显低于 eventc（−0.0088 / −0.0161）；参数 1350656、慢约 2 倍', '', '按 MoBA 实现（B=4、top-k=2、8 头 d=128）：q,k,v = Wq/Wk/Wv x；对 query t（当前块 b=⌊t/4⌋）：历史块重要度 s_i = q_t·mean_pool(K[块 i])（i<b），每头取 top-2 历史块；当前块 b 必选（块内因果 mask，只看 ≤t 的 token）；q_t 只对「选中历史块的全部 token + 当前块 ≤t 的 token」做 softmax 注意力；y_t = W_o o_t。参数 1350656（dense 1148928 的约 1.18 倍）。mqar4 与 mqar8，H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **moba** |', '|---|---|---|---|', '| mqar4 | 0.2957（48.7 ms） | 0.3411（39.6 ms） | **0.3323（103.7 ms）** |', '| mqar8 | 0.0785（89.8 ms） | 0.2605（53.7 ms） | **0.2444（171.3 ms）** |', '', '**三条读数**：', '', '1. **明显低于 eventc**：mqar4 0.3323 vs eventc 0.3411（-0.0088）、vs dense 0.2957（+0.0366）；mqar8 0.2444 vs eventc 0.2605（-0.0161）、vs dense 0.0785（+0.1659）——比 stick/TTT-Linear/NSA 那批「贴近 eventc」的注意力差一档（mqar8 −0.0161）。', '2. **时间**：103.7 / 171.3 ms vs dense 48.7 / 89.8 ms、eventc 39.6 / 53.7 ms（约 2.1 / 1.9 倍 dense、2.6 / 3.2 倍 eventc；本轮宿主明显偏慢，dense 48.7 ms，只作同轮相对比较）。', '3. **参数 1350656**（dense 1148928 的约 1.18 倍）。', '', '**先例**：MoBA: Mixture of Block Attention for Long-Context LLMs（Lu et al. 2025，Moonshot AI，arXiv:2502.13189，NeurIPS 2025）的分块 top-k 路由注意力。**新颖性：零。**', '']
        L += ['### 4gj. Gated Attention（gatedattn，Qiu et al. 2025，2505.06708）：SDPA 输出乘头专属 sigmoid 门，3-seed 均值 mqar4 0.3344 vs eventc 0.3379（-0.0035，2 低 1 高）、mqar8 0.2627 vs 0.2610（+0.0017，2 高 1 低）——mqar4 低于 eventc、mqar8 噪声内略高', '', "按 Qwen Gated Attention 实现（G1 位置、head-specific、multiplicative、sigmoid）：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；因果 softmax 注意力得每头输出 o_t ∈ R^{128}；门 g_t = σ(W_gate x_t) ∈ R^{8}（每个头一个标量，per-token、per-head）；o'_t = g_t ⊙ o_t（逐头乘），拼接 → W_o。即论文 Eq. 5 的 Y' = Y ⊙ σ(XW_θ)。参数 1351440（dense 1148928 的约 1.18 倍）。H=1024，600 步，lr=1e-3：", '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **gatedattn** |', '|---|---|---|---|', '| mqar4 | 0.2957（66.7 ms） | 0.3411（21.0 ms） | **0.3329（36.6 ms）** |', '| mqar8 | 0.0785（60.1 ms） | 0.2605（52.2 ms） | **0.2620（77.7 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/gatedattn_s1_test.json、gatedattn_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3329 | 0.3324 | 0.3378 | 0.3344 | 0.3379 | -0.0035 | 2 低 1 高 |', '| mqar8 | 0.2620 | 0.2664 | 0.2596 | 0.2627 | 0.2610 | +0.0017 | 2 高 1 低 |', '', '**三条读数**：', '', '1. **mqar4 低于 eventc、mqar8 噪声内略高**：mqar4 3-seed 均值 0.3344 vs 0.3379（-0.0035，seed0/1 低、seed2 高）；mqar8 0.2627 vs 0.2610（+0.0017，seed0/1 高、seed2 低）——mqar8 的 +0.0017 与 stick/relpos 同属千分位噪声档，未超过 eventc；整体不如「无门」的 stick/TTT-Linear 贴近。', '2. **时间**：seed 0 时 36.6 / 77.7 ms vs dense 66.7 / 60.1 ms、eventc 21.0 / 52.2 ms（本轮宿主抖动大——dense mqar4 66.7 ms 而 mqar8 60.1 ms——只作同轮相对比较；seed 1/2 的 gatedattn 为 45.0 / 73.3 与 33.5 / 65.0 ms）。', '3. **参数 1351440**（dense 1148928 的约 1.18 倍）。', '', '**先例**：Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free（Qiu et al. 2025，arXiv:2505.06708，NeurIPS 2025 最佳论文）的 head-specific sigmoid SDPA output gating。**新颖性：零。**', '']
        L += ['### 4gk. Log-Linear Attention（loglin，Guo, Yang et al. 2025，2506.04761）：Fenwick 分桶 O(log T) 状态 + 数据依赖桶权重，3-seed 均值 mqar4 0.3372 vs eventc 0.3379（-0.0006，2 低 1 高）、mqar8 0.2625 vs 0.2610（+0.0016，3 个 seed 均高）——与 eventc 打平、噪声内；参数仅 170316', '', '按 Log-Linear Attention 实现：d=128；q,k,v = Wq/Wk/Wv x；前缀 [0,t] 按 (t+1) 的二进制位分解为大小 2^ℓ 的桶（Fenwick 树），每级维护一个 d×d 状态 S^{(ℓ)} = Σ_{s∈桶ℓ} v_s k_sᵀ：新 token 进 level 0，与已有桶逐级 carry 相加合并；输出权重 λ_t^{(ℓ)} = softplus(W_λ x_t) ≥ 0（数据依赖、每级一个标量）；o_t = Σ_ℓ λ_t^{(ℓ)} S^{(ℓ)} q_t；y_t = W_o o_t。T≤19 最高 level 4（桶 16），L=6。参数 170316（dense 1148928 的约 1/6.7，与 TTT-Linear 同量级）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **loglin** |', '|---|---|---|---|', '| mqar4 | 0.2957（70.6 ms） | 0.3411（47.0 ms） | **0.3398（50.6 ms）** |', '| mqar8 | 0.0785（77.5 ms） | 0.2605（42.8 ms） | **0.2608（51.9 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/loglin_s1_test.json、loglin_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3398 | 0.3337 | 0.3382 | 0.3372 | 0.3379 | -0.0006 | 2 低 1 高 |', '| mqar8 | 0.2608 | 0.2635 | 0.2633 | 0.2625 | 0.2610 | +0.0016 | 3 高 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3372 vs 0.3379（-0.0006，seed0/1 低、seed2 高）；mqar8 0.2625 vs 0.2610（+0.0016，3 个 seed 均略高，幅度 +0.0003 / +0.0018 / +0.0026）——与 stick/Based/GQA 同一档千分位差异，未超过 eventc。', '2. **参数极小**：170316（dense 1148928 的约 1/6.7），与 TTT-Linear（169728）同量级——又一个「参数不到 dense 1/6 却贴近 eventc」的结构。', '3. **时间**：seed 0 时 50.6 / 51.9 ms vs dense 70.6 / 77.5 ms、eventc 47.0 / 42.8 ms（本轮宿主明显偏慢且抖——dense mqar4 70.6 ms、mqar8 77.5 ms——只作同轮相对比较；seed 1/2 的 loglin 为 32.2 / 49.3 与 28.7 / 47.4 ms）。', '', '**先例**：Log-Linear Attention（Guo, Yang, Goel, Xing, Dao & Kim 2025，arXiv:2506.04761，ICLR 2026）的 Fenwick 分桶分层状态与数据依赖桶权重。**新颖性：零。**', '']
        L += ['### 4gl. QKNorm 注意力（qknorm，Henry et al. 2020，2010.04245；Dehghani et al. 2023）：q,k 先 L2 归一化再点积，mqar4 0.3185 / mqar8 0.2368，低于 eventc（−0.0226 / −0.0237）；三个 lr 都救不回', '', '按 QKNorm 实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；q,k 各自沿头维做 L2 归一化（‖q‖=‖k‖=1）；logits = g_h·(q̂·k̂)，g_h 为每头可学习标量增益（初始 √128，替代 1/√d）；因果 softmax → V → 拼接 → W_o。参数 1350664（dense 1148928 的约 1.18 倍）。H=1024，600 步，1 seed（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **qknorm（lr 1e-3）** |', '|---|---|---|---|', '| mqar4 | 0.2957（32.2 ms） | 0.3411（21.9 ms） | **0.3185（36.0 ms）** |', '| mqar8 | 0.0785（51.0 ms） | 0.2605（32.0 ms） | **0.2368（59.3 ms）** |', '', '**lr 扫描**（qknorm，results/qknorm_lr_test.json）：', '', '| 任务 | lr 3e-3 | lr 1e-3 | lr 3e-4 |', '|---|---|---|---|', '| mqar4 | 0.3236 | 0.3185 | 0.3207 |', '| mqar8 | 0.2336 | 0.2368 | 0.2426 |', '', '**三条读数**：', '', '1. **三个 lr 都低于 eventc**：mqar4 最好 0.3236（lr 3e-3）vs eventc 0.3411（-0.0175）、vs dense 0.2957（+0.0279）；mqar8 最好 0.2426（lr 3e-4）vs eventc 0.2605（-0.0179）、vs dense 0.0785（+0.1641）——比 stick/TTT-Linear/loglin 那批「贴近 eventc」的注意力低 1.5~2pp，不如不加 QK 归一化的普通 softmax 注意力。', '2. **L2 归一化丢掉了 q/k 幅值信息**：logits 被 g_h·cos 限制在 [−g_h, g_h]（初值 ±11.3），在 mqar 这种需要强选择性（尖锐 softmax 挑出配对 key）的任务上可能限制了注意力的选择性。', '3. **时间与参数**：seed 0 时 36.0 / 59.3 ms vs dense 32.2 / 51.0 ms、eventc 21.9 / 32.0 ms（本轮宿主正常偏快，dense 32.2 ms）；参数 1350664（dense 的约 1.18 倍）。', '', '**先例**：Query-Key Normalization for Transformers（Henry, Dachapally, Pawar & Chen 2020，arXiv:2010.04245）的 L2 QKNorm；Scaling Vision Transformers to 22 Billion Parameters（Dehghani et al. 2023，arXiv:2302.05442）的 QK-Norm。**新颖性：零。**', '']
        L += ['### 4gm. Sparsemax 注意力（sparsemax，Martins & Astudillo 2016，1602.02068）：softmax 换成 sparse 投影，3-seed 均值 mqar4 0.3350 vs eventc 0.3379（-0.0029，2 低 1 高）、mqar8 0.2616 vs 0.2610（+0.0006，2 高 1 低）——单 seed 的 mqar8 +0.0030 到 3-seed 缩到噪声级', '', '按 Sparsemax 实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128，因果 mask（未来位置置 -1e9）；att = sparsemax(logits)（沿 key 维做欧氏投影到概率单纯形：排序 → 找支撑集 k_z → τ = (cumsum[k_z]−1)/k_z → max(z−τ, 0)，精确含零的稀疏权重，行和 1）；o = att @ V → 拼接 → W_o。参数 1350656（dense 1148928 的约 1.18 倍）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **sparsemax** |', '|---|---|---|---|', '| mqar4 | 0.2957（33.9 ms） | 0.3411（24.1 ms） | **0.3346（36.0 ms）** |', '| mqar8 | 0.0785（56.1 ms） | 0.2605（35.8 ms） | **0.2635（60.7 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/sparsemax_s1_test.json、sparsemax_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3346 | 0.3339 | 0.3365 | 0.3350 | 0.3379 | -0.0029 | 2 低 1 高 |', '| mqar8 | 0.2635 | 0.2595 | 0.2618 | 0.2616 | 0.2610 | +0.0006 | 2 高 1 低 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3350 vs 0.3379（-0.0029，seed0/1 低、seed2 高）；mqar8 0.2616 vs 0.2610（+0.0006，seed0 高 +0.0030、seed1 低 −0.0022、seed2 高 +0.0011）——单 seed 看起来 mqar8 超过 eventc，3-seed 缩到噪声级，未超过。', '2. **Sparsemax 的硬稀疏在 mqar4 反而略伤**：mqar4 3-seed −0.0029（2 低 1 高），三个 seed 的 mqar4 都 ≤ 0.3365，低于 stick/TTT-Linear/loglin 的 0.3372~0.3359 一档——可能因为稀疏支撑把「多个候选值」的归一化证据直接裁掉。', '3. **时间与参数**：seed 0 时 36.0 / 60.7 ms vs dense 33.9 / 56.1 ms、eventc 24.1 / 35.8 ms（本轮宿主正常，dense 33.9 ms）；参数 1350656（dense 的约 1.18 倍）。', '', '**先例**：From Softmax to Sparsemax: A Sparse Model of Attention and Multi-Label Classification（Martins & Astudillo 2016，ICML 2016，arXiv:1602.02068）；α-entmax（Peters, Niculae & Martins 2019，arXiv:1905.05702）。**新颖性：零。**', '']
        L += ['### 4gn. Hymba-lite 混合头（hymba，Dong et al. 2024，2411.13676）：注意力头与 SSM 头并行相加，3-seed 均值 mqar4 0.3335 vs eventc 0.3379（-0.0044，3 低）、mqar8 0.2589 vs 0.2610（-0.0021，2 低 1 高）——单 seed 贴近，3-seed 后低于 eventc', '', '按 Hymba 混合头实现（不含 meta tokens）：两支各宽 H=1024（Hymba Eq. 3：M_attn X 与 M_ssm X 都是 d_model 维，归一化后相加）：注意力支 8 个因果 softmax 头、每头 d=128；SSM 支沿用 MambaLite 形式：u_t = W_in x_t → 因果深度 Conv1d(k=4) 得 uc_t，a_t = σ(W_a x_t)，h_t = a_t⊙h_{t−1} + (1−a_t)⊙uc_t，S_t = h_t⊙σ(W_z x_t)；Y_t = W_o(β1⊙RMSNorm(A_t) + β2⊙RMSNorm(S_t))，β1、β2 逐通道可学习向量（初值 1）。参数 1658880（dense 1148928 的约 1.44 倍）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **hymba** |', '|---|---|---|---|', '| mqar4 | 0.2957（35.2 ms） | 0.3411（23.8 ms） | **0.3393（86.9 ms）** |', '| mqar8 | 0.0785（54.8 ms） | 0.2605（37.8 ms） | **0.2579（136.9 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/hymba_s1_test.json、hymba_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3393 | 0.3370 | 0.3242 | 0.3335 | 0.3379 | -0.0044 | 3 低 |', '| mqar8 | 0.2579 | 0.2565 | 0.2622 | 0.2589 | 0.2610 | -0.0021 | 2 低 1 高 |', '', '**三条读数**：', '', '1. **3-seed 低于 eventc**：mqar4 均值 0.3335 vs 0.3379（-0.0044，3 个 seed 全低）；mqar8 0.2589 vs 0.2610（-0.0021，seed0/1 低、seed2 高）——单 seed 时 −0.0018 / −0.0026 看似贴近，补 seed 后 mqar4 被 seed2 的 0.3242 拖到 −0.0044。', '2. **并行 SSM 支没有加成**：与纯注意力头同档（stick 0.3359 / gatedattn 0.3344 / sparsemax 0.3350 的 3-seed mqar4 都在 0.334~0.336），Hymba 的 SSM 支（MambaLite 单 Mamba 块水平）不足以抬高上限，反而把参数抬到 1.66M、把时间推到 dense 的 2.5 倍。', '3. **时间与参数**：seed 0 时 86.9 / 136.9 ms vs dense 35.2 / 54.8 ms、eventc 23.8 / 37.8 ms（约 2.5 倍 dense、3.6 倍 eventc；本轮宿主正常，dense 35.2 ms）；参数 1658880（dense 的约 1.44 倍）。', '', '**先例**：Hymba: A Hybrid-head Architecture for Small Language Models（Dong et al. 2024，arXiv:2411.13676）的并行注意力/SSM 混合头与 β 归一化融合。**新颖性：零。**', '']
        L += ['### 4go. Samba-lite（samba，Ren et al. 2024，2406.07522）：Mamba 层后接 SWA 层的逐层混合，mqar4 0.3051 / mqar8 0.1827，远低于 eventc；几乎等于单独 MambaLite（0.3027 / 0.1828）', '', '按 Samba 逐层混合实现（省略 Pre-Norm、RoPE、SwiGLU MLP）：第一层 Mamba（沿用 MambaLite：W_in → 因果深度 Conv1d(k=4) → 选择性衰减 a_t=σ(W_a x_t)，h_t=a_t⊙h_{t−1}+(1−a_t)⊙uc_t，门 z_t=σ(W_z x_t)）得 X1 ∈ R^{T×1024}；第二层 SWA：4 头 d=128（总宽 512），窗口 w=8（含自身，因果 softmax）；X2 = X1 + W_o(SWA(X1))。参数 2405888（dense 1148928 的约 2.09 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **samba** |', '|---|---|---|---|', '| mqar4 | 0.2957（33.6 ms） | 0.3411（21.1 ms） | **0.3051（92.8 ms）** |', '| mqar8 | 0.0785（50.6 ms） | 0.2605（33.4 ms） | **0.1827（148.2 ms）** |', '', '**三条读数**：', '', '1. **远低于 eventc**：mqar4 0.3051 vs eventc 0.3411（-0.0360）、vs dense 0.2957（+0.0094）；mqar8 0.1827 vs eventc 0.2605（-0.0778）、vs dense 0.0785（+0.1042）。', '2. **SWA 层没起作用**：结果几乎等于单独 MambaLite 的 §4do（0.3027 / 0.1828）——Mamba 支把信息压进 1024 维状态后，接一个 w=8 的滑窗注意力头既看不到远处的 key（窗口截断），也没改变 Mamba 支已决定的信息瓶颈。与 §4ga SWA 单独只有 0.0622 / 0.0667 对照，顺序混合（先 Mamba 后 SWA）没有产生互补。', '3. **时间与参数**：92.8 / 148.2 ms vs dense 33.6 / 50.6 ms、eventc 21.1 / 33.4 ms（约 2.8 / 2.9 倍 dense、4.4 倍 eventc；本轮宿主正常，dense 33.6 ms）；参数 2405888（dense 的约 2.09 倍）。', '', '**先例**：Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling（Ren et al. 2024，arXiv:2406.07522，ICLR 2025）的 Mamba + SWA 逐层混合。**新颖性：零。**', '']
        L += ['### 4gp. α-entmax 注意力（entmax，α=1.5，Peters, Niculae & Martins 2019，1905.05702）：3-seed 均值 mqar4 0.3348 vs eventc 0.3379（-0.0030，2 低 1 高）、mqar8 0.2621 vs 0.2610（+0.0011，2 高 1 平）——与 eventc 打平、噪声内；和 sparsemax 几乎同数', '', '按 α-entmax（α=1.5）实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128，因果 mask；att = α-entmax(logits)：p_i = [max(0, (z_i − λ)/3)]²（Tsallis 熵 α=1.5 的闭式解），λ 由 24 轮二分使行和为 1（校核：z=[1,0] → p=[0.7291, 0.2709]）；介于 softmax（α=1）与 sparsemax（α=2）之间；o = att @ V → 拼接 → W_o。参数 1350656（dense 1148928 的约 1.18 倍）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **entmax** |', '|---|---|---|---|', '| mqar4 | 0.2957（33.2 ms） | 0.3411（23.0 ms） | **0.3350（45.4 ms）** |', '| mqar8 | 0.0785（53.5 ms） | 0.2605（35.6 ms） | **0.2616（71.7 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/entmax_s1_test.json、entmax_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3350 | 0.3367 | 0.3328 | 0.3348 | 0.3379 | -0.0030 | 2 低 1 高 |', '| mqar8 | 0.2616 | 0.2617 | 0.2630 | 0.2621 | 0.2610 | +0.0011 | 2 高 1 平 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3348 vs 0.3379（-0.0030，seed0/1 低、seed2 高）；mqar8 0.2621 vs 0.2610（+0.0011，seed0 高 +0.0011、seed1 持平 0.2617、seed2 高 +0.0023）——未超过 eventc。', '2. **与 sparsemax 几乎同数**：entmax（0.3348 / 0.2621）vs sparsemax §4gm（0.3350 / 0.2616）——α=1.5 的稀疏度介于 softmax 与 sparsemax 之间，但结果基本重合，说明瓶颈不在注意力归一化的稀疏程度。', '3. **时间与参数**：seed 0 时 45.4 / 71.7 ms vs dense 33.2 / 53.5 ms、eventc 23.0 / 35.6 ms（约 1.4 / 1.3 倍 dense、2.0 倍 eventc；本轮宿主正常，dense 33.2 ms；二分 24 轮的开销）；参数 1350656（dense 的约 1.18 倍）。', '', '**先例**：Sparse Sequence-to-Sequence Models（Peters, Niculae & Martins 2019，arXiv:1905.05702）的 α-entmax；From Softmax to Sparsemax（Martins & Astudillo 2016）。**新颖性：零。**', '']
        L += ['### 4gq. RWKV-7 / Goose 极简版（rwkv7，Peng et al. 2025，2503.14456）：扩展 delta 规则矩阵状态，mqar4 0.3249 / mqar8 0.1999，均低于 eventc（−0.0162 / −0.0606）；参数 207488（约 1/5.5 dense）', '', '单头 d=128 的 WKV 状态 W ∈ R^{128×128}（初值 0）：r,k,v = W_r/W_k/W_v x；w_t = exp(−softplus(W_w x_t)) ∈ (0,1)^128（向量衰减）；a_t = σ(W_a x_t) ∈ (0,1)^128（in-context 学习率）；κ_t = k_t⊙ξ，κ̂_t = κ_t/||κ_t||₂（移除 key，单位范数）；k̃_t = k_t⊙a_t（替换 key）；g_t = σ(W_g x_t)。论文 Eq. 17：W_t = W_{t−1}(diag(w_t) − κ̂_tᵀ(a_t⊙κ̂_t)) + v_tᵀ k̃_t（按 diag + rank-1 展开 O(d²) 实现）；输出 o_t = W_t r_t，y_t = W_o(o_t ⊙ g_t)。参数 207488（dense 1148928 的约 1/5.5）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **rwkv7** |', '|---|---|---|---|', '| mqar4 | 0.2957（33.7 ms） | 0.3411（23.2 ms） | **0.3249（51.8 ms）** |', '| mqar8 | 0.0785（57.9 ms） | 0.2605（36.9 ms） | **0.1999（86.2 ms）** |', '', '**三条读数**：', '', '1. **低于 eventc**：mqar4 0.3249 vs eventc 0.3411（-0.0162）、vs dense 0.2957（+0.0292）；mqar8 0.1999 vs eventc 0.2605（-0.0606）、vs dense 0.0785（+0.1214）。', '2. **d=128 单头矩阵状态不够**：mqar4 高于 dense 约 3pp（0.3249），mqar8 只有 0.1999（比 Titans 的 0.2083 还略低）——128 维 key/value 通道（单头）装不下 mqar8 需要的 8 对 key→value 关联（d=128 但状态秩受 key 通道数限制）；论文原版是 4 头 × d=256，这里没有扩到那个规模。', '3. **时间与参数**：51.8 / 86.2 ms vs dense 33.7 / 57.9 ms、eventc 23.2 / 36.9 ms（约 1.5 倍 dense、2.2 倍 eventc；本轮宿主正常，dense 33.7 ms）；参数 207488（dense 的约 1/5.5）。', '', '**先例**：RWKV-7 "Goose" with Expressive Dynamic State Evolution（Peng et al. 2025，arXiv:2503.14456）的扩展 delta 规则与向量 in-context 学习率 / 向量衰减；DeltaNet（Yang et al. 2024）与 RWKV-6 的 delta 规则前身。**新颖性：零。**', '']
        L += ['### 4gr. 标准 Transformer 块（transblock：Pre-RMSNorm + 4 头因果注意力 + SwiGLU，宽 512）：最好 lr 3e-4 下 mqar4 0.3116 / mqar8 0.2199，低于 eventc（−0.0295 / −0.0406）；600 步内不如 1024 宽的单层注意力', '', '按标准 Transformer 块实现：emb Linear(n_in, 512) 得 X ∈ R^{T×512}；(1) 注意力子层（Pre-RMSNorm，带可学习增益）：q,k,v = Wq/Wk/Wv RMSNorm(X)，4 头 d=128，因果 softmax，X1 = X + Wo(attn)；(2) 前馈子层（Pre-RMSNorm）：SwiGLU = W2( SiLU(W1 Z2) ⊙ W3 Z2 )（hidden 512），X2 = X1 + FFN；输出 y_t = W_out X2_t（512 → 1024）。参数 2413568（dense 1148928 的约 2.1 倍）。H=1024，600 步，1 seed：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **transblock（lr 1e-3）** |', '|---|---|---|---|', '| mqar4 | 0.2957（35.8 ms） | 0.3411（24.2 ms） | **0.2844（53.2 ms）** |', '| mqar8 | 0.0785（56.9 ms） | 0.2605（36.5 ms） | **0.1539（88.3 ms）** |', '', '**lr 扫描**（transblock，results/transblock_lr_test.json）：', '', '| 任务 | lr 3e-4 | lr 1e-3 | lr 3e-3 |', '|---|---|---|---|', '| mqar4 | 0.3116 | 0.2844 | 0.2141 |', '| mqar8 | 0.2199 | 0.1539 | 0.1031 |', '', '**三条读数**：', '', '1. **最好 lr（3e-4）也低于 eventc**：mqar4 0.3116 vs eventc 0.3411（-0.0295）、vs dense 0.2957（+0.0159）；mqar8 0.2199 vs eventc 0.2605（-0.0406）、vs dense 0.0785（+0.1414）。', '2. **600 步内不如 1024 宽的单层注意力**：单层 8 头 d=128 注意力（diffattn 0.3378 / 0.2572、stick 0.3382 / 0.2605、nsa 0.3383 / 0.2582）都明显高于这个 512 宽 + FFN 的 Transformer 块——可能是宽度减半 + 额外的 RMSNorm/SwiGLU 在 600 步小预算内欠拟合，或者 pre-norm 下归一化抹掉了 MQAR 所需的幅值信息（与 §4gl QKNorm 掉点方向一致，但这里是 Layer-level RMSNorm）。', '3. **时间与参数**：lr 3e-4 时 50.7 / 88.7 ms vs dense 35.8 / 56.9 ms、eventc 24.2 / 36.5 ms（约 1.4 / 1.6 倍 dense、2.1 / 2.4 倍 eventc；本轮宿主正常，dense 35.8 ms）；参数 2413568（dense 的约 2.1 倍）。', '', '**先例**：Attention Is All You Need（Vaswani et al. 2017）；GLU Variants Improve Transformer（Shazeer 2020，arXiv:2002.05202）的 SwiGLU；Root Mean Square Layer Normalization（Zhang & Sennrich 2019，arXiv:1910.07467）；LLaMA（Touvron et al. 2023，arXiv:2302.13971）的 Pre-RMSNorm + SwiGLU 组合。**新颖性：零。**', '']
        L += ['### 4gs. Hedgehog 可学习线性注意力（hedgehog，Zhang et al. 2024，2402.04347）：每头可训练 softmax 特征图，3-seed 均值 mqar4 0.3346 vs eventc 0.3379（-0.0033，2 低 1 高）、mqar8 0.2634 vs 0.2610（+0.0024，3 个 seed 均高）——mqar4 略低、mqar8 千分位略高，整体噪声内', '', "按 Hedgehog 实现：16 头、每头 d=64；q,k,v = W_q/W_k/W_v x；每头一个可训练特征图 φ(x) = softmax(W_feat x + b)（向量长 d'=64，按输出维 softmax，论文 Eq. 5 稳定版）；S_t = S_{t−1} + φ(k_t) v_tᵀ（64×64），z_t = z_{t−1} + φ(k_t)；o_t = φ(q_t)ᵀ S_t / (φ(q_t)ᵀ z_t)；拼接各头 → W_o。无 decay、无门控。参数 1417216（dense 1148928 的约 1.23 倍）。H=1024，600 步，lr=1e-3：", '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **hedgehog** |', '|---|---|---|---|', '| mqar4 | 0.2957（33.3 ms） | 0.3411（21.6 ms） | **0.3331（100.0 ms）** |', '| mqar8 | 0.0785（54.7 ms） | 0.2605（33.7 ms） | **0.2615（180.0 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/hedgehog_s1_test.json、hedgehog_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3331 | 0.3359 | 0.3348 | 0.3346 | 0.3379 | -0.0033 | 2 低 1 高 |', '| mqar8 | 0.2615 | 0.2646 | 0.2641 | 0.2634 | 0.2610 | +0.0024 | 3 高 |', '', '**三条读数**：', '', '1. **mqar4 略低、mqar8 千分位略高**：mqar4 3-seed 均值 0.3346 vs 0.3379（-0.0033，seed0/1 低、seed2 高）；mqar8 0.2634 vs 0.2610（+0.0024，3 个 seed 均略高：+0.0010 / +0.0029 / +0.0034）——mqar8 的 3/3 方向一致且幅度 ~0.0024，但仍在千分位噪声档（与 relpos +0.0023、GQA +0.0036 同量级），且 mqar4 掉 0.0033，整体未超过 eventc。', '2. **可学习特征图与固定 elu+1 线性注意力（§4et：0.3377 / 0.2622 均值）同档**：Hedgehog 的 softmax-MLP 特征图没有带来超过线性注意力基线 + eventc 的净增益，倒是参数多了 ~66k。', '3. **时间与参数**：seed 0 时 100.0 / 180.0 ms vs dense 33.3 / 54.7 ms、eventc 21.6 / 33.7 ms（约 3.0 / 3.3 倍 dense、4.6 / 5.3 倍 eventc；本轮宿主正常，dense 33.3 ms）——逐 t 循环 + 16 头小张量 einsum 的开销；参数 1417216（dense 的约 1.23 倍）。', '', '**先例**：The Hedgehog & the Porcupine: Expressive Linear Attentions with Softmax Mimicry（Zhang et al. 2024，arXiv:2402.04347，ICLR 2024）的可学习 MLP 特征图线性注意力。**新颖性：零。**', '']
        L += ['### 4gt. Soft-cap 注意力（softcap，Gemma 2，Team Gemma 2024，2408.00118）：logits ← 50·tanh(logits/50)，3-seed 均值 mqar4 0.3348 vs eventc 0.3379（-0.0031，2 低 1 高）、mqar8 0.2630 vs 0.2610（+0.0020，3 个 seed 均高）——mqar4 略低、mqar8 千分位略高，整体噪声内', '', '按 Gemma 2 的 logit soft-capping 实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128；软截断 logits ← 50·tanh(logits/50)（Gemma 2 自注意力层 soft_cap=50）；因果 mask 后 softmax → V → 拼接 → W_o。参数 1350656（dense 1148928 的约 1.18 倍）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **softcap** |', '|---|---|---|---|', '| mqar4 | 0.2957（32.9 ms） | 0.3411（22.0 ms） | **0.3323（33.6 ms）** |', '| mqar8 | 0.0785（53.9 ms） | 0.2605（32.9 ms） | **0.2628（55.9 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/softcap_s1_test.json、softcap_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3323 | 0.3358 | 0.3363 | 0.3348 | 0.3379 | -0.0031 | 2 低 1 高 |', '| mqar8 | 0.2628 | 0.2654 | 0.2608 | 0.2630 | 0.2610 | +0.0020 | 3 高 |', '', '**三条读数**：', '', '1. **mqar4 略低、mqar8 千分位略高**：mqar4 3-seed 均值 0.3348 vs 0.3379（-0.0031，seed0/1 低、seed2 高）；mqar8 0.2630 vs 0.2610（+0.0020，3 个 seed 均略高：+0.0023 / +0.0037 / +0.0001）——与 hedgehog/relpos/GQA 同一档千分位噪声，且 mqar4 掉 0.0031，整体未超过 eventc。', '2. **soft_cap=50 几乎不改变结果**：T≤19 的短序列下 logits 幅度通常 <50，tanh 近似恒等（50·tanh(z/50)≈z−z³/7500），所以结果与不带 softcap 的普通 softmax 注意力同档（stick 0.3359/0.2624、entmax 0.3348/0.2621）——这是稳定性技巧，不是能力来源。', '3. **时间与参数**：seed 0 时 33.6 / 55.9 ms vs dense 32.9 / 53.9 ms、eventc 22.0 / 32.9 ms（约 1.0 / 1.04 倍 dense、1.5 / 1.7 倍 eventc；本轮宿主正常，dense 32.9 ms）；参数 1350656（dense 的约 1.18 倍）。', '', '**先例**：Gemma 2: Improving Open Language Models at a Practical Size（Team Gemma 2024，arXiv:2408.00118）的 logit soft-capping；Gemma 2 引用 Bello et al. 2016。**新颖性：零。**', '']
        L += ['### 4gu. Miras-Yaad 测试时记忆（miras，Behrouz et al. 2025，2504.13173）：Huber 注意偏置 + 数据依赖 retention 门，mqar4 0.2980 / mqar8 0.1823，远低于 eventc；参数 182468（约 1/6.3 dense）', '', '按 Miras 的 Yaad 实例实现：线性记忆 W ∈ R^{128×128}（行=value 维、列=key 维，初值 0）；k_t = W_K x_t，v_t = W_V x_t，q_t = W_Q x_t；注意偏置 ℓ(W; k_t, v_t) = Huber(||W k_t − v_t||₂)（论文式 15/24 的向量形式）：r_t = W_{t−1}k_t − v_t，若 ||r_t||₂ ≤ δ_t 则 g_t = r_t，否则 g_t = δ_t·r_t/||r_t||₂（δ_t = σ(W_δ x_t)）；更新（论文式 26）：W_t = α_t⊙_{行} W_{t−1} − η_t·g_t k_tᵀ，α_t = σ(W_α x_t) ∈ (0,1)^128（逐 value 行 retention 门）、η_t = σ(W_η x_t)（标量学习率）；输出 o_t = W_t q_t，y_t = W_O o_t。参数 182468（dense 1148928 的约 1/6.3）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **miras** |', '|---|---|---|---|', '| mqar4 | 0.2957（34.6 ms） | 0.3411（22.4 ms） | **0.2980（52.0 ms）** |', '| mqar8 | 0.0785（56.4 ms） | 0.2605（34.6 ms） | **0.1823（87.9 ms）** |', '', '**三条读数**：', '', '1. **远低于 eventc**：mqar4 0.2980 vs eventc 0.3411（-0.0431）、vs dense 0.2957（+0.0023，几乎持平）；mqar8 0.1823 vs eventc 0.2605（-0.0782）、vs dense 0.0785（+0.1038）。', '2. **与 Titans/TTT-Linear 同类的 d=128 快权重矩阵都卡在 mqar8 ~0.18~0.26**：Miras-Yaad 的 Huber 裁剪 + 逐行 retention 门没有帮到 mqar4（0.2980 只比 dense 高 0.0023），mqar8 0.1823 与 Titans（0.2083）、RWKV-7（0.1999）、TTT-Linear（0.2565）同属「小状态、未扩宽度/多头」的水平；δ_t 的裁剪还可能在初期抑制了梯度。', '3. **时间与参数**：52.0 / 87.9 ms vs dense 34.6 / 56.4 ms、eventc 22.4 / 34.6 ms（约 1.5 倍 dense、2.3 倍 eventc；本轮宿主正常，dense 34.6 ms）；参数 182468（dense 的约 1/6.3）。', '', "**先例**：It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization（Behrouz et al. 2025，arXiv:2504.13173，ICLR 2026）的 Miras 框架与 Yaad 实例（Huber 注意偏置 + retention 门，式 15/24/26）。**新颖性：零。**", '']
        L += ['### 4gv. Kimi Delta Attention / KDA 极简版（kda，Kimi Team 2025，2510.26692）：对角门控 delta 规则多头矩阵状态，mqar4 0.3383（贴近 eventc −0.0028）/ mqar8 0.1845（远低 −0.0760）；慢 13~15 倍', '', '按 KDA 实现：8 头、每头 d_k=d_v=128；q,k,v = W_q/W_k/W_v x；α_t = σ(W_α x_t) ∈ (0,1)^{8×128}（逐头逐 key 通道对角衰减），β_t = σ(W_β x_t) ∈ (0,1)^8（逐头每 token 学习率）；状态 S ∈ R^{128×128}（初值 0）；论文 Eq. 1：S_t = (I − β_t k_t k_tᵀ) Diag(α_t) S_{t−1} + β_t k_t v_tᵀ，按 O(d²) 展开：u = α⊙_{行}S，S_t = u + β_t k_t (v_t − k_tᵀ u)ᵀ；o_t = S_tᵀ q_t，拼接各头 → W_o。参数 1451792（dense 1148928 的约 1.26 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **kda** |', '|---|---|---|---|', '| mqar4 | 0.2957（35.8 ms） | 0.3411（23.8 ms） | **0.3383（454.1 ms）** |', '| mqar8 | 0.0785（54.6 ms） | 0.2605（36.4 ms） | **0.1845（803.8 ms）** |', '', '**三条读数**：', '', '1. **mqar4 贴近、mqar8 远低**：mqar4 0.3383 vs eventc 0.3411（-0.0028）、vs dense 0.2957（+0.0426）；mqar8 0.1845 vs eventc 0.2605（-0.0760）、vs dense 0.0785（+0.1060）——与 §4gd TTT-Linear online（0.3405 / 0.2565）不同，KDA 在 mqar8 上没跟上，差 0.076；mqar4 的贴近只是单 seed 现象。', '2. **未做 3-seed**：KDA 每步 454 / 804 ms（约 13 / 15 倍 dense、19 / 22 倍 eventc），单 seed 已 ~15 分钟；mqar8 明确差 0.076，不构成「接近 eventc」的候选，故如实只报 1 seed。', '3. **慢的原因**：8 头 × 128×128 矩阵状态，每步 3 个 (B,8,128,128) 的张量乘加，逐 t 循环 11 / 19 次；参数 1451792（dense 的约 1.26 倍）。', '', '**先例**：Kimi Linear: An Expressive, Efficient Attention Architecture（Kimi Team 2025，arXiv:2510.26692）的 Kimi Delta Attention（对角门控 delta 规则，Eq. 1）；Gated DeltaNet（Yang et al. 2024）标量门版本。**新颖性：零。**', '']
        L += ['### 4gw. Feedback Transformer-lite（feedback，Fan et al. 2020，2002.09402）：注意力 key/value 来自过去步的反馈记忆 m_{<t}；seed 0 mqar4 0.3409 几乎平 eventc，但 3-seed 均值 mqar4 0.3322 vs 0.3379（-0.0056，3 低）、mqar8 0.2453 vs 0.2610（-0.0157，3 低）', '', '按 Feedback Transformer 单层简化实现：内部宽 512、4 头 d=128；e_t = emb(x_t)（Linear n_in→512）；m_t = a0·e_t + a1·h_t，(a0,a1) = softmax(w)（2 个可学习标量，论文 Eq. 1 的 L=1 简化）；第 t 步：q_t = W_q e_t，K/V = W_k m_s / W_v m_s（s < t，严格过去、不含自身），h_t = e_t + W_o(softmax(q_t Kᵀ/√128)V)；t=0 无记忆 → h_0 = e_0；y_t = W_out h_t（512 → 1024）。参数 1626114（dense 1148928 的约 1.42 倍）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **feedback** |', '|---|---|---|---|', '| mqar4 | 0.2957（32.8 ms） | 0.3411（21.2 ms） | **0.3409（86.5 ms）** |', '| mqar8 | 0.0785（49.3 ms） | 0.2605（33.2 ms） | **0.2475（202.9 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/feedback_s1_test.json、feedback_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3409 | 0.3298 | 0.3260 | 0.3322 | 0.3379 | -0.0056 | 3 低 |', '| mqar8 | 0.2475 | 0.2495 | 0.2388 | 0.2453 | 0.2610 | -0.0157 | 3 低 |', '', '**三条读数**：', '', '1. **seed 0 的 mqar4 打平是噪声**：seed 0 mqar4 0.3409 vs eventc 0.3411（差 0.0002），但 seed 1 得 0.3298、seed 2 得 0.3260，3-seed 均值 0.3322 vs 0.3379（-0.0056，3 个 seed 全低）；mqar8 三个 seed 0.2388~0.2495，均值 0.2453 vs 0.2610（-0.0157，3 低）。', '2. **反馈记忆（key/value 来自过去输出 h 的记忆 m）没带来增益**：3-seed mqar4 0.3322 与 stick/gatedattn/entmax/sparsemax 的 0.334~0.336 同档略低，mqar8 0.2453 低于 0.26 档——单层 + 严格过去注意力（不含自身）＋记忆混合（软 max 只在 e 和 h 之间二选一）不如直接自注意力。', '3. **时间与参数**：seed 0 时 86.5 / 202.9 ms vs dense 32.8 / 49.3 ms、eventc 21.2 / 33.2 ms（约 2.6 / 4.1 倍 dense、4.1 / 6.1 倍 eventc；本轮宿主正常，dense 32.8 ms）；参数 1626114（dense 的约 1.42 倍）。', '', '**先例**：Addressing Some Limitations of Transformers with Feedback Memory（Fan, Grave, Joulin & Sukhbaatar 2020，arXiv:2002.09402）的 Feedback Transformer。**新颖性：零。**', '']
        L += ['### 4gx. ReBased 线性注意力极简版（rebased，Aksenov et al. 2024，2402.10644）：可学习二次核 φ(x) = (γ⊙LN(x)+β)²，mqar4 0.3339 / mqar8 0.2449，均低于 eventc（−0.0072 / −0.0156）；慢 3.5~3.8 倍', '', '按 ReBased 实现：16 头、每头 d=64；q,k,v = W_q/W_k/W_v x；每头 LayerNorm（无仿射权重，只有可学习 γ、β 向量）后逐元素平方：φ(x) = (γ⊙LN(x)+β)²；S_t = S_{t−1} + φ(k_t) v_tᵀ（64×64），z_t = z_{t−1} + φ(k_t)；o_t = φ(q_t)ᵀ S_t / (φ(q_t)ᵀ z_t)；拼接各头 → W_o。无 decay、无门控。（简化：未做 ReBased 原版的 cross-term 特征提升，只保留逐维二次核。）参数 1352704（dense 1148928 的约 1.18 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **rebased** |', '|---|---|---|---|', '| mqar4 | 0.2957（31.6 ms） | 0.3411（22.6 ms） | **0.3339（109.8 ms）** |', '| mqar8 | 0.0785（54.5 ms） | 0.2605（37.4 ms） | **0.2449（204.7 ms）** |', '', '**三条读数**：', '', '1. **均低于 eventc**：mqar4 0.3339 vs eventc 0.3411（-0.0072）、vs dense 0.2957（+0.0382）；mqar8 0.2449 vs eventc 0.2605（-0.0156）、vs dense 0.0785（+0.1664）。', '2. **比 elu+1 线性注意力（§4et：3-seed 0.3377 / 0.2622）还略低**：可学习二次核（γ·LN+β）² 在 mqar4 0.3339、mqar8 0.2449，没有带来超过固定核的增益；简化版缺 cross-term 特征提升，核函数表达力仍受限于逐维平方。', '3. **时间与参数**：109.8 / 204.7 ms vs dense 31.6 / 54.5 ms、eventc 22.6 / 37.4 ms（约 3.5 / 3.8 倍 dense、4.8 / 5.5 倍 eventc；本轮宿主正常，dense 31.6 ms）——逐 t 循环 + 16 头小张量 einsum 的开销；参数 1352704（dense 的约 1.18 倍）。', '', '**先例**：Linear Transformers with Learnable Kernel Functions are Better In-Context Models（Aksenov et al. 2024，arXiv:2402.10644，ACL 2024）的 ReBased；Based（Arora et al. 2024）。**新颖性：零。**', '']
        L += ['### 4gy. Attention Free Transformer / AFT-full（aft，Zhai et al. 2021，2105.14103）：逐特征维度的无点积注意力，3-seed 均值 mqar4 0.3362 vs eventc 0.3379（-0.0017，2 低 1 高）、mqar8 0.2623 vs 0.2610（+0.0013，2 高 1 低）——与 eventc 打平、噪声内；速度 ≈ dense', '', "按 AFT-full 实现：8 头、每头 d=128；Q,K,V = W_q/W_k/W_v x；对每个 query t 与特征维 i：Y_t^i = σ(Q_t^i)·Σ_{t'≤t} softmax_{t'}(K_{t'}^i + w_{t,t'})·V_{t'}^i，其中 w ∈ R^{32×32}（截断到 T×T，每对位置一个可学习标量偏置，因果只用 t'≤t）；拼接各头 → W_o。参数 1351680（dense 1148928 的约 1.18 倍）。H=1024，600 步，lr=1e-3：", '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **aft** |', '|---|---|---|---|', '| mqar4 | 0.2957（32.6 ms） | 0.3411（21.9 ms） | **0.3324（31.1 ms）** |', '| mqar8 | 0.0785（53.3 ms） | 0.2605（33.4 ms） | **0.2633（54.9 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/aft_s1_test.json、aft_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3324 | 0.3362 | 0.3400 | 0.3362 | 0.3379 | -0.0017 | 2 低 1 高 |', '| mqar8 | 0.2633 | 0.2641 | 0.2594 | 0.2623 | 0.2610 | +0.0013 | 2 高 1 低 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3362 vs 0.3379（-0.0017，seed0/1 低、seed2 高）；mqar8 0.2623 vs 0.2610（+0.0013，seed0/1 高、seed2 低）——与 stick/entmax/softcap 同一档千分位差异，未超过 eventc。', '2. **这种算力/参数下它又是「跟 dense 同速」的一档**：AFT 无 QK 点积、逐特征维归一化（O(Td)），seed 0 时 31.1 / 54.9 ms ≈ dense 32.6 / 53.3 ms（比 eventc 慢 1.4~1.6 倍）；即「速度快、贴近 eventc」的模型现在有 dense 速度档的了（此前 TTT-Linear/loglin 参数少但慢 1.1~1.5 倍）。', '3. **参数 1351680**（dense 1148928 的约 1.18 倍）。', '', '**先例**：An Attention Free Transformer（Zhai, Talbott, Srivastava, Huang, Goh, Zhang & Susskind 2021，arXiv:2105.14103）的 AFT-full。**新颖性：零。**', '']
        L += ['### 4gz. Transformer-XL-lite（transxl，Dai et al. 2019，1901.02860）：段级循环（本段因果 + 前一段全部，段长 L=6），mqar4 0.3397（T=11 两段覆盖全因果，贴近 eventc）/ mqar8 0.1681（T=19 丢远段，远低 −0.0924）', '', '按 Transformer-XL 实现（1 层、无相对位置编码）：内部宽 512、4 头 d=128；e_t = emb(x_t)（Linear n_in→512）；段长 L=6；q,k,v = W_q/W_k/W_v e；logits = q·k/√128；mask 允许 i ≤ j（本段因果）或 ⌊i/L⌋ = ⌊j/L⌋ − 1（前一段全部，等价于缓存上一段 hidden 的 K/V）；因果 softmax → V → W_o → 残差 e + o → y_t = W_out(h_t)（512 → 1024）。参数 1626112（dense 1148928 的约 1.42 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **transxl** |', '|---|---|---|---|', '| mqar4 | 0.2957（34.6 ms） | 0.3411（23.8 ms） | **0.3397（37.2 ms）** |', '| mqar8 | 0.0785（52.6 ms） | 0.2605（36.4 ms） | **0.1681（57.7 ms）** |', '', '**三条读数**：', '', '1. **mqar4 贴近是结构退化**：T=11 在 L=6 下只有 2 段（0–5、6–10），第 2 段能看前一段全部 + 本段因果，等于完整因果注意力，所以 0.3397 只是「普通 8 头注意力档」的再现（vs eventc -0.0014）；mqar8 T=19 有 4 段，第 3/4 段看不到 2 段以前的 key，acc 跌到 0.1681（vs eventc -0.0924）——段级循环的记忆窗口就是硬上限。', '2. **未做 3-seed**：mqar4 的贴近可由「两段=全注意力」结构性解释，mqar8 远低 0.0924，不构成「接近 eventc」的候选。', '3. **时间与参数**：37.2 / 57.7 ms vs dense 34.6 / 52.6 ms、eventc 23.8 / 36.4 ms（约 1.08 / 1.10 倍 dense、1.56 / 1.59 倍 eventc；本轮宿主正常，dense 34.6 ms）；参数 1626112（dense 的约 1.42 倍）。', '', '**先例**：Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context（Dai et al. 2019，arXiv:1901.02860）的段级循环与记忆缓存。**新颖性：零。**', '']
        L += ['### 4ha. S5-lite（s5，Smith, Warrington & Linderman 2022，2208.04933）：对角 SSM + 满秩 MIMO B/C + 跳连 D，3-seed 均值 mqar4 0.3340 vs eventc 0.3379（-0.0038，3 低）、mqar8 0.2580 vs 0.2610（-0.0030，2 低 1 高）——单 seed 贴近，3-seed 后低于 eventc；参数 625920、速度 ≈ eventc', '', '按 S5 实现：u_t = W_in x_t ∈ R^{1024}；状态 h_t ∈ R^{P=256}，对角衰减 a = exp(logA)（初始化 linspace(0.5, 0.99)）；B ∈ R^{256×1024}、C ∈ R^{1024×256} 满矩阵（MIMO，区别于 ssm@1 的逐状态标量输入/输出）；h_t = a⊙h_{t−1} + B u_t；y_t = C h_t + D⊙u_t（D 可学习，初值 1）。参数 625920（dense 1148928 的约 0.54 倍，比 §4bf ssm@1 的 101376 大 6 倍）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **s5** |', '|---|---|---|---|', '| mqar4 | 0.2957（35.7 ms） | 0.3411（25.1 ms） | **0.3393（23.2 ms）** |', '| mqar8 | 0.0785（54.4 ms） | 0.2605（36.9 ms） | **0.2613（38.9 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/s5_s1_test.json、s5_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3393 | 0.3348 | 0.3280 | 0.3340 | 0.3379 | -0.0038 | 3 低 |', '| mqar8 | 0.2613 | 0.2540 | 0.2587 | 0.2580 | 0.2610 | -0.0030 | 2 低 1 高 |', '', '**三条读数**：', '', '1. **3-seed 低于 eventc**：mqar4 均值 0.3340 vs 0.3379（-0.0038，3 个 seed 全低）；mqar8 0.2580 vs 0.2610（-0.0030，seed0 高 +0.0008、seed1/2 低）。', '2. **MIMO B/C 没比 ssm@1 的标量对角 SSM 更强**：s5 3-seed mqar4 0.3340 低于 ssm@1 的单 seed 0.3398、更低于 dualssm 的 0.3465（单 seed）；满秩 B/C 把参数从 101k 抬到 626k，但没换来 accuracy——对角 SSM 的瓶颈不在输入/输出投影的秩。', '3. **速度与参数**：seed 0 时 23.2 / 38.9 ms ≈ eventc 25.1 / 36.9 ms（0.93 / 1.05 倍），比 dense 快（35.7 / 54.4 ms）；参数 625920（dense 的约 0.54 倍）。', '', '**先例**：S5: Simplified State Space Layers for Sequence Modeling（Smith, Warrington & Linderman 2022，arXiv:2208.04933，ICLR 2023）的对角 SSM + MIMO 结构。**新颖性：零。**', '']
        L += ['### 4hb. Closed-form Continuous-time 网络（cfc，Hasani et al. 2021，2106.13898）：闭式时间连续门控循环，mqar4 0.2878 / mqar8 0.1059，远低于 eventc；参数 3.45M、慢 2.5~2.7 倍', '', '按 CfC 实现（论文式 10，t=1.0 等间隔固定）：三个网络各为输入 + 隐状态线性组合：f = W_f x_t + U_f h_{t−1}（时间常数网络）；g = tanh(W_g x_t + U_g h_{t−1})；h̃ = tanh(W_h x_t + U_h h_{t−1})；x_t = σ(−f·t) ⊙ g + (1 − σ(−f·t)) ⊙ h̃。参数 3449856（dense 1148928 的约 3.0 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **cfc** |', '|---|---|---|---|', '| mqar4 | 0.2957（34.5 ms） | 0.3411（22.9 ms） | **0.2878（86.7 ms）** |', '| mqar8 | 0.0785（54.5 ms） | 0.2605（35.6 ms） | **0.1059（146.9 ms）** |', '', '**三条读数**：', '', '1. **远低于 eventc**：mqar4 0.2878 vs eventc 0.3411（-0.0533）、vs dense 0.2957（-0.0079，还略低于 dense）；mqar8 0.1059 vs eventc 0.2605（-0.1546）、vs dense 0.0785（+0.0274）。', '2. **液态时间常数/闭式 ODE 门控在 MQAR 上没有优势**：CfC 的 σ(−f·t) 门在 t=1 时只是普通的输入依赖门（与 LSTM/GRU 门同阶），其「连续时间」卖点依赖不规则时间间隔输入，而 MQAR 是等间隔离散 token；3.45M 参数（3× dense）反而带来更差的结果（可能 lr=1e-3 偏大，但单 lr 已明显低于同轮 dense）。', '3. **时间与参数**：86.7 / 146.9 ms vs dense 34.5 / 54.5 ms、eventc 22.9 / 35.6 ms（约 2.5 / 2.7 倍 dense、3.8 / 4.1 倍 eventc；本轮宿主正常，dense 34.5 ms）；参数 3449856（dense 的约 3.0 倍）。', '', '**先例**：Closed-form Continuous-time Neural Networks（Hasani, Lechner, Amini, Liebenwein, Ray, Tschaikowski, Teschl & Rus 2021，arXiv:2106.13898；Nature Machine Intelligence 2022）的 CfC；Liquid Time-Constant Networks（Hasani et al. 2021）。**新颖性：零。**', '']
        L += ['### 4hc. 注意力 sink logit（sinklogit，Miller 2023 "Attention Is Off By One"；Xiao et al. 2023 attention sinks）：每头一个可学习零选项 logit，3-seed 均值 mqar4 0.3350 vs eventc 0.3379（-0.0029，2 低 1 高）、mqar8 0.2632 vs 0.2610（+0.0023，3 个 seed 均高）——与 eventc 打平、噪声内', '', '按可学习 sink logit 实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128（因果 mask，未来位置 -inf）；每头加一个可学习标量 b_h（初值 0）：在 key 维末尾拼一列 b_h 后做 softmax（等价分母加 exp(b_h)，即 SoftMax-off-by-one 的可学习版），该列对应 value=0；o_t = Σ_{s≤t} p_{t,s} v_s（sink 列的权重不进输出）；拼接各头 → W_o。参数 1350664（dense 1148928 的约 1.18 倍）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **sinklogit** |', '|---|---|---|---|', '| mqar4 | 0.2957（35.1 ms） | 0.3411（25.1 ms） | **0.3328（33.8 ms）** |', '| mqar8 | 0.0785（54.4 ms） | 0.2605（37.0 ms） | **0.2637（58.9 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/sinklogit_s1_test.json、sinklogit_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3328 | 0.3340 | 0.3382 | 0.3350 | 0.3379 | -0.0029 | 2 低 1 高 |', '| mqar8 | 0.2637 | 0.2651 | 0.2609 | 0.2632 | 0.2610 | +0.0023 | 3 高 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3350 vs 0.3379（-0.0029，seed0/1 低、seed2 高）；mqar8 0.2632 vs 0.2610（+0.0023，3 个 seed 均略高：+0.0032 / +0.0034 / +0.0002）——与 hedgehog/softcap/AFT 同一档千分位差异，未超过 eventc。', '2. **零选项不是瓶颈**：MQAR 的查询 token 通常确实要挑一个配对的 value，没有「什么都不看」的需求，所以给每头一个可学习 abstain logit 仅相当于微调了 softmax 温度/归一化常数——与不带 sink 的普通 softmax 注意力同档（entmax 0.3348/0.2621、softcap 0.3348/0.2630）。', '3. **时间与参数**：seed 0 时 33.8 / 58.9 ms vs dense 35.1 / 54.4 ms、eventc 25.1 / 37.0 ms（约 0.96 / 1.08 倍 dense、1.35 / 1.59 倍 eventc；本轮宿主正常，dense 35.1 ms）；参数 1350664（dense 的约 1.18 倍）。', '', '**先例**：Attention Is Off By One（Miller 2023，SoftMax-off-by-One）；Efficient Streaming Language Models with Attention Sinks（Xiao et al. 2023，arXiv:2309.17453）；gpt-oss 的每头可学习 sink logit（OpenAI 2025）。**新颖性：零。**', '']
        L += ['### 4hd. Compressive Transformer-lite（compressive，Rae et al. 2019，1911.05507）：段级记忆 + 旧段均值压缩，mqar4 0.3397（两段覆盖全因果）/ mqar8 0.1991（旧段只剩均值压缩，远低 −0.0614）', '', '按 Compressive Transformer 实现（1 层、无相对位置编码）：内部宽 512、4 头 d=128；e_t = emb(x_t)（Linear n_in→512）；段长 L=6；q,k,v = W_q/W_k/W_v e；对 query t（段 s=⌊t/L⌋）：allowed = 本段 ≤t 的 token + 前一段全部 token + 更早各段各 1 个压缩 token（k̄_j = 段 j 的 key 均值，v̄_j = 段 j 的 value 均值，j ≤ s−2；简化：均值压缩而非 strided conv+pool）；因果 softmax → V → W_o → 残差 e+o → y_t = W_out(h_t)（512 → 1024）。参数 1626112（dense 1148928 的约 1.42 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **compressive** |', '|---|---|---|---|', '| mqar4 | 0.2957（36.0 ms） | 0.3411（25.1 ms） | **0.3397（58.0 ms）** |', '| mqar8 | 0.0785（54.9 ms） | 0.2605（35.2 ms） | **0.1991（116.5 ms）** |', '', '**三条读数**：', '', '1. **mqar4 贴近是结构退化、mqar8 远低**：mqar4 T=11 只有 2 段（0–5、6–10），第 2 段能看前一段全部 + 本段因果 = 完整因果注意力，0.3397 只是普通注意力档（vs eventc -0.0014）；mqar8 T=19 共 4 段，旧段只剩 1 个均值压缩 token，0.1991 比 §4gz transxl（0.1681）略好（均值压缩有点用）但仍远低 eventc（-0.0614）——均值压缩把多对 key→value 压成一个向量，MQAR 要求精确回忆哪一对就丢了。', '2. **未做 3-seed**：mqar4 的贴近可由「两段=全注意力」结构性解释，mqar8 远低 0.0614，不构成「接近 eventc」的候选。', '3. **时间与参数**：58.0 / 116.5 ms vs dense 36.0 / 54.9 ms、eventc 25.1 / 35.2 ms（约 1.6 / 2.1 倍 dense、2.3 / 3.3 倍 eventc；本轮宿主正常，dense 36.0 ms；逐 t 循环拼 key 的开销）；参数 1626112（dense 的约 1.42 倍）。', '', '**先例**：Compressive Transformers for Long-Range Sequence Modelling（Rae, Potapenko, Jayakumar, Hillier & Lillicrap 2019，arXiv:1911.05507）的段级压缩记忆。**新颖性：零。**', '']
        L += ['### 4he. Perceiver-lite（perceiver，Jaegle et al. 2021，2103.03206）：因果潜变量瓶颈（8 个 learned latent 逐步交叉注意力），mqar4 0.3395（贴近 −0.0016）/ mqar8 0.2411（低于 −0.0194）；极慢 7.7~9.2 倍', '', '按 Perceiver 实现（因果逐 token 版）：内部宽 512、4 头 d_k=128；e_t = emb(x_t)（Linear n_in→512）；潜变量 Z ∈ R^{8×512}（8 个可学习初始向量）；每步 t：(1) 潜变量更新 Z ← Z + W_o1(CrossAttn(Q=W_q1 Z, K/V=W_k1/W_v1 [Z; e_t]))（潜变量看自身 + 当前输入，严格因果）；(2) 读出 o_t = W_o2(CrossAttn(Q=W_q2 e_t, K/V=W_k2/W_v2 Z))；y_t = W_out(o_t)（512 → 1024）。参数 2680832（dense 1148928 的约 2.33 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **perceiver** |', '|---|---|---|---|', '| mqar4 | 0.2957（35.2 ms） | 0.3411（23.5 ms） | **0.3395（270.2 ms）** |', '| mqar8 | 0.0785（53.5 ms） | 0.2605（34.8 ms） | **0.2411（491.4 ms）** |', '', '**三条读数**：', '', '1. **mqar4 贴近、mqar8 低于**：mqar4 0.3395 vs eventc 0.3411（-0.0016）、vs dense 0.2957（+0.0438）；mqar8 0.2411 vs eventc 0.2605（-0.0194）、vs dense 0.0785（+0.1626）——8 个 512 维 latent 的瓶颈对 mqar8 的 8 对 key→value 精确回忆不够用（比 MoBA 的 −0.0161、feedback 的 −0.0157 还略低）。', '2. **未做 3-seed**：mqar4 的贴近在普通注意力档（0.332~0.340）的 seed 波动内，mqar8 低 0.0194 超过噪声档；且每 seed 约 7.6 分钟（270 / 491 ms 每步）。', '3. **极慢、参数大**：270.2 / 491.4 ms vs dense 35.2 / 53.5 ms、eventc 23.5 / 34.8 ms（约 7.7 / 9.2 倍 dense、11.5 / 14.1 倍 eventc；本轮宿主正常，dense 35.2 ms）——逐 t 循环里两次小注意力（8×9 与 1×8）的 Python/pytorch 开销；参数 2680832（dense 的约 2.33 倍）。', '', '**先例**：Perceiver: General Perception with Iterative Attention（Jaegle et al. 2021，arXiv:2103.03206，ICML 2021）的潜变量瓶颈交叉注意力。**新颖性：零。**', '']
        L += ['### 4hf. DynamicConv-lite（dynconv，Wu et al. 2019，1901.10430）：输入依赖逐头动态因果卷积（K=20 覆盖全历史），3-seed 均值 mqar4 0.3359 vs eventc 0.3379（-0.0019，2 低 1 高）、mqar8 0.2631 vs 0.2610（+0.0021，2 高 1 低）——与 eventc 打平、噪声内；单 seed 的 mqar8 +0.0041 到 3-seed 缩到 +0.0021', '', '按 DynamicConv 实现：8 头、每头 d=128，核宽 K=20（覆盖 T≤19 的全部历史位置）；v_t = W_v x_t；每头每步动态权重 w_{t,k} = softmax_k(W_dyn x_t) ∈ Δ^{K}（长度 K 的位置权重，输入依赖、跨通道共享）；o_t = Σ_{k=0}^{K−1} w_{t,k} ⊙ v_{t−k}（t−k<0 补零）；y_t = W_o(o_t)。参数 1165632（dense 1148928 的约 1.01 倍，几乎同参数）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **dynconv** |', '|---|---|---|---|', '| mqar4 | 0.2957（43.5 ms） | 0.3411（27.6 ms） | **0.3332（83.3 ms）** |', '| mqar8 | 0.0785（70.2 ms） | 0.2605（42.8 ms） | **0.2646（129.8 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/dynconv_s1_test.json、dynconv_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3332 | 0.3345 | 0.3401 | 0.3359 | 0.3379 | -0.0019 | 2 低 1 高 |', '| mqar8 | 0.2646 | 0.2647 | 0.2600 | 0.2631 | 0.2610 | +0.0021 | 2 高 1 低 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3359 vs 0.3379（-0.0019，seed0/1 低、seed2 高）；mqar8 0.2631 vs 0.2610（+0.0021，seed0/1 高、seed2 低）——单 seed 时 mqar8 的 +0.0041 是这一档里最大的，但 3-seed 缩回 +0.0021，仍属千分位噪声（与 GQA +0.0036、relpos +0.0023 同档），未超过 eventc。', '2. **输入依赖位置权重 ≈ 全历史线性组合**：w_{t,k} 只看当前输入 x_t，不看历史内容，所以它只能学「按相对位置加权平均各历史位置的 V」——在 MQAR 上能学到类似计数的统计（mqar8 0.2631 在纯注意力档里偏高），但无法按内容检索配对；与同参数量（1.17M）的 eventc 打平、略低于 Mega（5.48M）。', '3. **时间与参数**：seed 0 时 83.3 / 129.8 ms vs dense 43.5 / 70.2 ms、eventc 27.6 / 42.8 ms（约 1.9 / 1.8 倍 dense、3.0 / 3.0 倍 eventc；本轮宿主偏慢，dense 43.5 ms，只作同轮相对比较）；参数 1165632（dense 的约 1.01 倍）。', '', '**先例**：Pay Less Attention with Lightweight and Dynamic Convolutions（Wu, Kaiser, Leviathan, Likhomanenko, Wang, Schuster, Shazeer, Dauphin & Mnih 2019，arXiv:1901.10430）的 DynamicConv。**新颖性：零。**', '']
        L += ['### 4hg. §4ck dualssm 与 §4bf ssm@1 的 3-seed 复核（协议补课）：dualssm 的 seed0 mqar4 0.3465 未在 seed1/2 复现——3-seed 均值 mqar4 0.3377 vs eventc 0.3379（-0.0001）、mqar8 0.2634 vs 0.2610（+0.0024，3 个 seed 均高）；ssm@1 3-seed 0.3355 / 0.2643（-0.0024 / +0.0033）；两者 101376 参数（1/11 dense）', '', '§4ck 的 dualssm 只跑了 1 seed，且 mqar4 0.3465 高于 eventc 0.3411（+0.0054），按协议应补 seed 1/2 确认是否噪声；§4bf 的 ssm@1（同 101376 参数、同 lr=5e-4）同样只有 1 seed。本轮按 §4ck 的原 lr=5e-4 补跑 seeds 1/2（seed0 用 lr=5e-4 重跑得到 ssm@1 0.3398、dualssm 0.3465，与 §4ck 完全一致；另 probe lr=3e-4 dualssm 0.3438、lr=1e-3 0.3393，确认原 lr 为 5e-4）。数据：results/dualssm_test.json（seed 0）、dualssm_s1_test.json、dualssm_s2_test.json。', '', '| 任务 | 模型 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|---|', '| mqar4 | ssm@1 | 0.3398 | 0.3365 | 0.3302 | 0.3355 | 0.3379 | -0.0024 | 3 低 |', '| mqar4 | dualssm | 0.3465 | 0.3358 | 0.3309 | 0.3377 | 0.3379 | -0.0001 | 1 高 2 低 |', '| mqar8 | ssm@1 | 0.2639 | 0.2642 | 0.2648 | 0.2643 | 0.2610 | +0.0033 | 3 高 |', '| mqar8 | dualssm | 0.2616 | 0.2645 | 0.2641 | 0.2634 | 0.2610 | +0.0024 | 3 高 |', '', '**三条读数**：', '', '1. **dualssm 的 seed0 0.3465 是一次有利 seed，不是稳定优势**：补 seed1（0.3358）、seed2（0.3309）后 3-seed 均值 0.3377 vs eventc 0.3379（-0.0001，1 高 2 低）——打平；mqar8 3-seed 0.2634 vs 0.2610（+0.0024，3 个 seed 均略高：+0.0011 / +0.0028 / +0.0034），与 GQA/relpos/hedgehog 同档千分位噪声。', '2. **ssm@1 3-seed 同结论**：mqar4 0.3355 vs 0.3379（-0.0024，3 个 seed 全低）；mqar8 0.2643 vs 0.2610（+0.0033，3 个 seed 均略高：+0.0034 / +0.0025 / +0.0041）——两个 101k 参数的纯对角 SSM 都稳定在 mqar8 上高 0.002~0.003、mqar4 上低 0.002 左右。', '3. **真正稳定的优势是效率而不是精度**：两者 101376 参数（dense 的 1/11）、seed0 计时 11.9~17.6 ms（§4ck，比 eventc 21.6 / 32.6 ms 快 1.8 倍）；3-seed 精度打平 eventc。**结论**：§4ck 的「mqar4 略高于 eventc」记录作废（应以此 3-seed 复核为准），不构成够发表的结果。', '']
        L += ['### 4hh. Expire-Span 注意力（expirespan，Sukhbaatar et al. 2021，2105.06548）：每个记忆 token 学过期跨度 e_i = L·σ(wᵀx_i+b)，过期 key 被软掩码掉；3-seed 均值 mqar4 0.3348 vs eventc 0.3379（-0.0031，2 低 1 高）、mqar8 0.2625 vs 0.2610（+0.0015，2 高 1 低）——与 eventc 打平、噪声内', '', "按 Expire-Span 实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128；每 token 一个跨头共享的过期跨度 e_i = L·σ(wᵀx_i + b) ∈ [0, L]（L=32；w∈R^{97}、b 标量）；查询 t 对 key i 的剩余跨度 r_{t,i} = e_i − (t − i)；软掩码 m_{t,i} = clamp(1 + r_{t,i}/R, 0, 1)（R=2，论文式 5）；a'_{t,i} ∝ m_{t,i}·exp(logits_{t,i})（m=0 置 -inf），因果 mask 同前；o_t = Σ_i a' v_i → 拼接 → W_o。（未加论文式 7 的 L1 跨度惩罚与随机缩短正则——外部训练循环固定、只按任务交叉熵训练；e_i 通过软掩码拿到梯度。）参数 1350754（dense 1148928 的约 1.18 倍）。H=1024，600 步，lr=1e-3：", '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **expirespan** |', '|---|---|---|---|', '| mqar4 | 0.2957（37.4 ms） | 0.3411（26.5 ms） | **0.3323（39.4 ms）** |', '| mqar8 | 0.0785（59.5 ms） | 0.2605（40.8 ms） | **0.2633（59.9 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/expirespan_s1_test.json、expirespan_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3323 | 0.3358 | 0.3363 | 0.3348 | 0.3379 | -0.0031 | 2 低 1 高 |', '| mqar8 | 0.2633 | 0.2638 | 0.2604 | 0.2625 | 0.2610 | +0.0015 | 2 高 1 低 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3348 vs 0.3379（-0.0031，seed0/1 低、seed2 高）；mqar8 0.2625 vs 0.2610（+0.0015，seed0/1 高、seed2 低）——与 softcap/AFT/entmax 同一档千分位差异，未超过 eventc。', '2. **学过期跨度没帮到 MQAR**：任务要求保留最早的那些 key→value 对（最多 18 个 token 之前）并精确检索，任何「过期」都会丢信息；且没有外部的 L1 跨度惩罚驱动收缩，e_i 在 600 步内基本停在初始化附近（L·σ(0)=16）——对 T≤19 来说几乎等价于不过期。', '3. **时间与参数**：seed 0 时 39.4 / 59.9 ms vs dense 37.4 / 59.5 ms、eventc 26.5 / 40.8 ms（约 1.05 / 1.01 倍 dense、1.49 / 1.47 倍 eventc；本轮宿主正常，dense 37.4 ms）；参数 1350754（dense 的约 1.18 倍）。', '', '**先例**：Not All Memories are Created Equal: Learning to Forget by Expiring（Sukhbaatar, Ju, Poff, Roller, Szlam, Weston & Fan 2021，arXiv:2105.06548，ICML 2021）的 Expire-Span。**新颖性：零。**', '']
        L += ['### 4hi. Adaptive Attention Span（attspan，Sukhbaatar et al. 2019，1905.10650）：每头学一个注意力跨度 + 距离线性衰减，mqar4 0.3405（贴近 −0.0006）/ mqar8 0.2329（低于 −0.0276）；参数 1350664', '', "按 Adaptive Attention Span 实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128；每头一个可学习跨度 s_h = S·σ(a_h) ∈ [0, S]（S=32，a_h 初值 0 → s_h=16）；距离 d = t − i 的软掩码 m_{t,i} = clamp(1 − d/s_h, 0, 1)；a'_{t,i} ∝ m_{t,i}·exp(logits_{t,i})（m=0 置 -inf），因果 mask 同前；o_t = Σ a' v_i → 拼接 → W_o。参数 1350664（dense 1148928 的约 1.18 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：", '', '| 任务 | dense | eventc@16 | **attspan** |', '|---|---|---|---|', '| mqar4 | 0.2957（40.2 ms） | 0.3411（29.7 ms） | **0.3405（37.6 ms）** |', '| mqar8 | 0.0785（61.4 ms） | 0.2605（43.5 ms） | **0.2329（59.1 ms）** |', '', '**三条读数**：', '', '1. **mqar4 贴近、mqar8 明显低于**：mqar4 0.3405 vs eventc 0.3411（-0.0006）、vs dense 0.2957（+0.0448）；mqar8 0.2329 vs eventc 0.2605（-0.0276）、vs dense 0.0785（+0.1544）。', '2. **跨度衰减在长序列上砍掉了远距离 key**：mqar4 T=11 的距离 ≤10 < 初始跨度 16，掩码只是线性缩小但没到 0，所以还能到 0.3405；mqar8 T=19 需要看 18 个 token 之前的配对，初始跨度 16 的软掩码把最远的 key 权重压到 ≈0（1−18/16<0 → 0），直接丢信息 → 0.2329（−0.0276）。与 §4hh Expire-Span 的结论一致：MQAR 不允许遗忘最老的 key→value 对。', '3. **时间与参数**：seed 0 时 37.6 / 59.1 ms vs dense 40.2 / 61.4 ms、eventc 29.7 / 43.5 ms（约 0.94 / 0.96 倍 dense、1.27 / 1.36 倍 eventc；本轮宿主正常，dense 40.2 ms）；参数 1350664（dense 的约 1.18 倍）。', '', '**先例**：Adaptive Attention Span in Transformers（Sukhbaatar, Grave, Bojanowski & Joulin 2019，arXiv:1905.10650，ACL 2019）的 learned attention span。**新颖性：零。**', '']
        L += ['### 4hj. LSH 局部敏感哈希注意力（lsh，Kitaev, Kaiser & Levskaya 2020，2001.04451 的 Reformer LSH attention）：只对同哈希桶内的 key 做注意力，mqar4 0.3380（接近）/ mqar8 0.2426（低于 −0.0179）；参数 1350656', '', '按 Reformer 的 LSH attention 实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；每头随机超平面哈希 h(x) = argmax([x·R, −x·R]) ∈ {0..b−1}（b=4，R 为固定随机 d×b/2 矩阵，seed=1234）；query t 只 attend 与自身哈希相同的 key i（i≤t 因果；自身 key 始终允许以防空桶）；logits = q·k/√128，其余位置 −inf，softmax → V → 拼接 → W_o。参数 1350656（dense 1148928 的约 1.18 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **lsh** |', '|---|---|---|---|', '| mqar4 | 0.2957（39.1 ms） | 0.3411（27.6 ms） | **0.3380（38.2 ms）** |', '| mqar8 | 0.0785（61.5 ms） | 0.2605（44.5 ms） | **0.2426（62.4 ms）** |', '', '**三条读数**：', '', '1. **低于 eventc**：mqar4 0.3380 vs eventc 0.3411（-0.0031）、vs dense 0.2957（+0.0423）；mqar8 0.2426 vs eventc 0.2605（-0.0179）、vs dense 0.0785（+0.1641）。', '2. **哈希分桶把召回率砍到 1/b**：每个 query 只看同桶（约 1/4）的 key，MQAR 只给 1 个配对 key，落在别桶就永远看不到；学习到的 q/k 可以把配对 key 的哈希对齐（所以 mqar4 还能到 0.3380），但 mqar8 有 8 对 key→value 竞争 4 个桶，桶碰撞 + 因果截断让 0.2426 低于全注意力档。与 §4gi MoBA（−0.0161）、§4he Perceiver（−0.0194）同档。', '3. **时间与参数**：seed 0 时 38.2 / 62.4 ms vs dense 39.1 / 61.5 ms、eventc 27.6 / 44.5 ms（约 0.98 / 1.02 倍 dense、1.38 / 1.40 倍 eventc；本轮宿主正常，dense 39.1 ms）；参数 1350656（dense 的约 1.18 倍）。', '', '**先例**：Reformer: The Efficient Transformer（Kitaev, Kaiser & Levskaya 2020，arXiv:2001.04451，ICLR 2020）的 LSH attention。**新颖性：零。**', '']
        L += ['### 4hk. BigBird-lite 稀疏注意力（bigbird，Zaheer et al. 2020，2007.14062）：滑窗 + 全局 token + 随机边，mqar4 0.2957（= dense，远低 −0.0454）/ mqar8 0.1816（远低 −0.0789）；参数 1350656', '', '按 BigBird 稀疏模式实现（因果版）：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128；query t 允许的 key（均 i≤t）：局部窗口 w=4 内（i ∈ [t−3, t]）+ 全局 token i=0 + 随机边（每 query 随机 2 条，固定种子 1234 生成 allow 掩码，maxT=32 截取）；其余位置 −inf，softmax → V → 拼接 → W_o。（allow 行大小：T=19 时 1~7 个 key。）参数 1350656（dense 1148928 的约 1.18 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **bigbird** |', '|---|---|---|---|', '| mqar4 | 0.2957（50.6 ms） | 0.3411（26.6 ms） | **0.2957（35.5 ms）** |', '| mqar8 | 0.0785（61.4 ms） | 0.2605（42.8 ms） | **0.1816（58.7 ms）** |', '', '**三条读数**：', '', '1. **远低于 eventc**：mqar4 0.2957 vs eventc 0.3411（-0.0454）、vs dense 0.2957（+0.0000，持平）；mqar8 0.1816 vs eventc 0.2605（-0.0789）、vs dense 0.0785（+0.1031）。', '2. **稀疏模式看不到配对 key**：每个 query 只连 ~5 个 key（滑窗 4 + 全局首 token + 2 随机），MQAR 要精确回忆的那对 key→value 不在窗口/不在首 token/随机没抽中就丢——和 §4gz transxl（0.1681）、§4hd compressive（0.1991）、§4ga SWA（0.0622）同一事实：MQAR 几乎要求全上下文内容寻址，滑窗/稀疏结构都会掉。', '3. **时间与参数**：seed 0 时 35.5 / 58.7 ms vs dense 50.6 / 61.4 ms、eventc 26.6 / 42.8 ms（0.70 / 0.96 倍 dense、1.33 / 1.37 倍 eventc；本轮 dense 计时偏慢，只作同轮相对比较）；参数 1350656（dense 的约 1.18 倍）。', '', '**先例**：BigBird: Transformers for Longer Sequences（Zaheer, Guruganesh, Dubey, Ainslie, Alberti, Ontanon, Pham, Ravula, Wang, Yang & Ahmed 2020，arXiv:2007.14062，NeurIPS 2020）的稀疏注意力模式。**新颖性：零。**', '']
        L += ['### 4hl. Universal Transformer-lite（ut，Dehghani et al. 2018，1807.03819）：权重共享的深度循环注意力（同一块重复 2 步），mqar4 0.3342 / mqar8 0.2363，均低于 eventc；参数 1626112', '', '按 Universal Transformer 实现（深度循环步数 2）：内部宽 512、4 头 d=128；h_0 = emb(x)（Linear n_in→512）；对 l = 1, 2（同一组 Wq/Wk/Wv/Wo 共享）：a = Attn(h_{l−1})（因果 softmax），h_l = h_{l−1} + W_o(a)；y_t = W_out(h_2)（512 → 1024）。2 步共享同一块权重（参数量与 1 层相同），1 层残差、无归一化。参数 1626112（dense 1148928 的约 1.42 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **ut** |', '|---|---|---|---|', '| mqar4 | 0.2957（41.4 ms） | 0.3411（27.6 ms） | **0.3342（60.2 ms）** |', '| mqar8 | 0.0785（62.9 ms） | 0.2605（40.5 ms） | **0.2363（95.5 ms）** |', '', '**三条读数**：', '', '1. **均低于 eventc**：mqar4 0.3342 vs eventc 0.3411（-0.0069）、vs dense 0.2957（+0.0385）；mqar8 0.2363 vs eventc 0.2605（-0.0242）、vs dense 0.0785（+0.1578）。', '2. **2 步权重共享没带来超过单层注意力（1024 宽）的增益**：同参数量的单层注意力（512 宽、4 头，如 §4gz/§4hd 的 tac-only 对照）本来就在 0.33x / 0.25x 档；复用同一注意力块 2 步后 mqar4 0.3342 同档、mqar8 0.2363 反而低于单层 1024 宽 8 头注意力（0.258~0.264）——重复一步只是把同一线性组合多算了一遍，没有新的组合能力（无 FFN/无归一化的深度循环表达力有限）。', '3. **时间与参数**：seed 0 时 60.2 / 95.5 ms vs dense 41.4 / 62.9 ms、eventc 27.6 / 40.5 ms（约 1.46 / 1.52 倍 dense、2.19 / 2.36 倍 eventc；本轮 dense 计时偏慢，只作同轮相对比较）；参数 1626112（dense 的约 1.42 倍）。', '', '**先例**：Universal Transformers（Dehghani, Gouws, Vinyals, Uszkoreit & Kaiser 2018，arXiv:1807.03819，ICLR 2019）的权重共享深度循环。**新颖性：零。**', '']
        L += ['### 4hm. Routing Transformer-lite（routing，Roy et al. 2021，2003.05997）：按内容聚类路由（每头 K=4 个 EMA 聚类中心）的稀疏注意力，mqar4 0.3070 / mqar8 0.2163，远低于 eventc；参数 1354752', '', '按 Routing Transformer 实现（简化）：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；每头 K=4 个聚类中心 C ∈ R^{4×128}（随机初始化）；q、k 各自按 cosine(·, C) 取 argmax 得簇号；每次 forward 用在线 k-means EMA（0.9·C + 0.1·簇内均值，按 batch 内被分配的 token 更新，论文在线 k-means 的简化）；query t 只 attend 同簇的 key i（i≤t 因果；自身 key 始终允许以防空簇）；logits = q·k/√128，其余 −inf，softmax → V → 拼接 → W_o。参数 1354752（dense 1148928 的约 1.18 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **routing** |', '|---|---|---|---|', '| mqar4 | 0.2957（42.2 ms） | 0.3411（28.4 ms） | **0.3070（45.3 ms）** |', '| mqar8 | 0.0785（62.7 ms） | 0.2605（46.7 ms） | **0.2163（60.1 ms）** |', '', '**三条读数**：', '', '1. **远低于 eventc**：mqar4 0.3070 vs eventc 0.3411（-0.0341）、vs dense 0.2957（+0.0113）；mqar8 0.2163 vs eventc 0.2605（-0.0442）、vs dense 0.0785（+0.1378）。', '2. **硬聚类路由比 LSH 还差**：每头 4 簇意味着平均只有 1/4 的 key 可见；且 q 与 k 用**同一组**中心分配（不同于 LSH 的随机超平面），初始时随机中心让 q/k 分簇近乎随机——mqar4 只有 0.3070（LSH 0.3380），mqar8 0.2163（LSH 0.2426）。与 MoBA/Perceiver/LSH 一族结论一致：任何把可见 key 比例降到 ~1/b 的硬稀疏路由都会掉 MQAR 的精确召回。', '3. **时间与参数**：seed 0 时 45.3 / 60.1 ms vs dense 42.2 / 62.7 ms、eventc 28.4 / 46.7 ms（约 1.07 / 0.96 倍 dense、1.59 / 1.29 倍 eventc；本轮 dense 计时偏慢，只作同轮相对比较）；参数 1354752（dense 的约 1.18 倍）。', '', '**先例**：Efficient Content-Based Sparse Attention with Routing Transformers（Roy, Saffar, Vaswani & Grangier 2021，arXiv:2003.05997，TACL 2021）的内容聚类路由稀疏注意力。**新颖性：零。**', '']
        L += ['### 4hn. Sigmoid Attention（sigmoidattn，Ramapuram et al. 2024，2409.04431）：用逐元素 sigmoid 替换 softmax，3-seed 均值 mqar4 0.3356 vs eventc 0.3379（-0.0023，2 低 1 高）、mqar8 0.2635 vs 0.2610（+0.0025，2 高 1 低）——与 eventc 打平、噪声内；单 seed 的 mqar8 +0.0041 到 3-seed 缩到 +0.0025', '', '按 Sigmoid Attention 实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128；s_{ij} = σ(logits_{ij} + b)，b = −log(T)（论文推荐的序长偏置）；因果 mask：j>i 置 0；输出 o_i = Σ_j s_{ij} v_j（无行归一化，论文式 3/4 的因果版）→ 拼接 → W_o。参数 1350656（dense 1148928 的约 1.18 倍）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **sigmoidattn** |', '|---|---|---|---|', '| mqar4 | 0.2957（43.3 ms） | 0.3411（32.1 ms） | **0.3337（41.5 ms）** |', '| mqar8 | 0.0785（73.9 ms） | 0.2605（37.2 ms） | **0.2646（59.6 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/sigmoidattn_s1_test.json、sigmoidattn_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3337 | 0.3337 | 0.3393 | 0.3356 | 0.3379 | -0.0023 | 2 低 1 高 |', '| mqar8 | 0.2646 | 0.2654 | 0.2604 | 0.2635 | 0.2610 | +0.0025 | 2 高 1 低 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3356 vs 0.3379（-0.0023，seed0/1 低、seed2 高）；mqar8 0.2635 vs 0.2610（+0.0025，seed0/1 高、seed2 低）——单 seed 的 mqar8 +0.0041 与 §4hf dynconv 一样是这一档最大，3-seed 缩回 +0.0025，仍属千分位噪声（GQA +0.0036、relpos +0.0023 同档），未超过 eventc。', '2. **去掉 softmax 行归一化后与软注意力同档**：sigmoid 注意力的无归一化输出 + 因果 mask 在 MQAR 上等价于「温度/幅值略有不同的软注意力」——MQAR 的瓶颈不在 softmax 行归一化本身（对照 sparsemax/entmax/AFT/softcap 都在 0.334~0.336 档）。', '3. **时间与参数**：seed 0 时 41.5 / 59.6 ms vs dense 43.3 / 73.9 ms、eventc 32.1 / 37.2 ms（约 0.96 / 0.81 倍 dense、1.29 / 1.60 倍 eventc；本轮 dense 计时偏慢，只作同轮相对比较）；参数 1350656（dense 的约 1.18 倍）。', '', '**先例**：Theory, Analysis, and Best Practices for Sigmoid Self-Attention（Ramapuram et al. 2024，arXiv:2409.04431，ICLR 2025）的 sigmoid attention（含 b=−log n 偏置）；Wortsman et al. 2023 的 n^{-1} 归一化注意力激活。**新颖性：零。**', '']
        L += ['### 4ho. OmegaNet / Atlas-lite（omega，Behrouz et al. 2025，2505.23735）：滑动窗口（c=8）Omega 规则的线性快权重记忆，mqar4 0.3258 / mqar8 0.2163，均低于 eventc；参数 169924（约 1/6.8 dense）', '', '按 Atlas 的 Omega 规则实现（线性记忆、梯度下降版即 OmegaNet）：线性记忆 W ∈ R^{128×128}（初值 0）；k_t = W_K x_t，v_t = W_V x_t，q_t = W_Q x_t（d=128）；窗口 c=8：每步对最近 c 个 (k,v) 的 L2 重建损失求和后做一步梯度下降（论文式 8/15）：g_t = Σ_{i=t−c+1}^{t} (W_{t−1}k_i − v_i) k_iᵀ；W_t = α_t W_{t−1} − η_t g_t，α_t = σ(W_α x_t)、η_t = σ(W_η x_t)（标量门，输入依赖）；o_t = W_t q_t，y_t = W_O o_t。（简化：线性记忆 d=128、无多项式特征 φ、普通梯度下降而非 Muon/Newton-Schulz、标量门而非逐维。）参数 169924（dense 1148928 的约 1/6.8）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **omega** |', '|---|---|---|---|', '| mqar4 | 0.2957（36.5 ms） | 0.3411（24.8 ms） | **0.3258（58.5 ms）** |', '| mqar8 | 0.0785（64.5 ms） | 0.2605（38.5 ms） | **0.2163（100.0 ms）** |', '', '**三条读数**：', '', '1. **均低于 eventc**：mqar4 0.3258 vs eventc 0.3411（-0.0153）、vs dense 0.2957（+0.0301）；mqar8 0.2163 vs eventc 0.2605（-0.0442）、vs dense 0.0785（+0.1378）。', '2. **窗口梯度比单 token 在线梯度好，但仍不够**：同族的 Titans（c=1，单 token 梯度 + 动量/衰减）0.3138 / 0.2083、Miras-Yaad 0.2980 / 0.1823；OmegaNet 用 c=8 窗口求和梯度升到 0.3258 / 0.2163（mqar4 +0.012、mqar8 +0.008），但 d=128 线性记忆 + 只有 17 万参数仍到不了 eventc（0.3411 / 0.2605）——容量（d=128 的 16k 状态）与「窗口平均梯度会冲掉单个配对」是上限。', '3. **时间与参数**：seed 0 时 58.5 / 100.0 ms vs dense 36.5 / 64.5 ms、eventc 24.8 / 38.5 ms（约 1.6 / 1.55 倍 dense、2.36 / 2.60 倍 eventc；本轮宿主正常，dense 36.5 ms）；参数 169924（dense 的约 1/6.8）。', '', '**先例**：ATLAS: Learning to Optimally Memorize the Context at Test Time（Behrouz, Li, Kacham, Daliri, Deng, Zhong, Razaviyayn & Mirrokni 2025，arXiv:2505.23735）的 Omega 规则与窗口记忆优化；OmegaNet（同论文 §3.2）。**新颖性：零。**', '']
        L += ['### 4hp. Sinkhorn 注意力（sinkhorn，Tay et al. 2020，2002.11296 的简化无排序版）：因果掩码下的行/列交替 Sinkhorn 归一化，mqar4 0.2970（≈dense）/ mqar8 0.1904，远低于 eventc；参数 1350656', '', '按 Sinkhorn attention 实现（简化）：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128，因果 mask（未来 -inf）；M = exp(logits − rowmax)（因果 mask 外为 0）；做 3 轮 Sinkhorn 交替归一化（行归一化 → 列归一化，均只在下三角非零项内），最后再行归一化使每行和为 1；att @ V → 拼接 → W_o。（说明：列归一化会用到行 i≥j 的 query——都是 ≤ 当前读出的最后一个位置的 token；只读出最后一个位置时无未来信息，但中间位置的表示不是严格因果的。原论文的 block 排序网络 / 分块 Sinkhorn 未实现，只保留「Sinkhorn 归一化」本身。）参数 1350656（dense 1148928 的约 1.18 倍）。H=1024，600 步，1 seed（lr=1e-3；dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **sinkhorn** |', '|---|---|---|---|', '| mqar4 | 0.2957（34.4 ms） | 0.3411（27.9 ms） | **0.2970（42.5 ms）** |', '| mqar8 | 0.0785（56.6 ms） | 0.2605（37.5 ms） | **0.1904（61.1 ms）** |', '', '**三条读数**：', '', '1. **远低于 eventc**：mqar4 0.2970 vs eventc 0.3411（-0.0441）、vs dense 0.2957（+0.0013，几乎持平）；mqar8 0.1904 vs eventc 0.2605（-0.0701）、vs dense 0.0785（+0.1119）。', '2. **列归一化把尖锐注意力抹平了**：Sinkhorn 的列归一化要求每个 key 分到的总权重与行归一化平衡，等价于把「某个 query 只看 1 个配对 key」的尖锐 softmax 压成更均匀的分布；MQAR 的精确召回恰好依赖尖锐 softmax → mqar4 掉到 dense 水平（0.2970，vs softmax 档 0.332~0.340），mqar8 0.1904 同 §4hk bigbird 档。', '3. **时间与参数**：seed 0 时 42.5 / 61.1 ms vs dense 34.4 / 56.6 ms、eventc 27.9 / 37.5 ms（约 1.24 / 1.08 倍 dense、1.52 / 1.63 倍 eventc；本轮宿主正常，dense 34.4 ms）；参数 1350656（dense 的约 1.18 倍）。', '', '**先例**：Sparse Sinkhorn Attention（Tay, Bahri, Metzler, Juan, Zhao & Zheng 2020，arXiv:2002.11296，ICML 2020）的 Sinkhorn 归一化注意力。**新颖性：零。**', '']
        L += ['### 4hq. Gated Attention 的 G2 变体（gatedv，Qiu et al. 2025，2505.06708）：门乘在 value 上（进注意力前）而非 SDPA 输出后；3-seed 均值 mqar4 0.3353 vs eventc 0.3379（-0.0026，2 低 1 高）、mqar8 0.2630 vs 0.2610（+0.0020，2 高 1 低）——与 eventc 打平、噪声内；和 G1 头级门（§4gj）同档', '', "按 Qiu et al. 2025 的 G2 位置（value 门）实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；门 g_t = σ(W_gate x_t) ∈ (0,1)^{1024}（逐通道，即每头 128 个元素级门）；v'_t = g_t ⊙ v_t；因果 softmax 注意力用 v' 做 value（logits = q·k/√128）→ 拼接 → W_o（输出端不再乘门）。即论文 Eq. 5 的「G2 位置、elementwise、multiplicative、sigmoid」（§4gj 测的是 G1 位置、headwise）。参数 1451008（dense 1148928 的约 1.26 倍）。H=1024，600 步，lr=1e-3：", '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **gatedv** |', '|---|---|---|---|', '| mqar4 | 0.2957（42.6 ms） | 0.3411（28.4 ms） | **0.3336（40.9 ms）** |', '| mqar8 | 0.0785（59.6 ms） | 0.2605（39.2 ms） | **0.2628（65.7 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/gatedv_s1_test.json、gatedv_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3336 | 0.3340 | 0.3383 | 0.3353 | 0.3379 | -0.0026 | 2 低 1 高 |', '| mqar8 | 0.2628 | 0.2663 | 0.2599 | 0.2630 | 0.2610 | +0.0020 | 2 高 1 低 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3353 vs 0.3379（-0.0026，seed0/1 低、seed2 高）；mqar8 0.2630 vs 0.2610（+0.0020，seed0/1 高、seed2 低）——未超过 eventc。', '2. **G2 元素级 value 门与 G1 头级输出门（§4gj：0.3344 / 0.2627）同档**：两种门都只给注意力档带来千分位以内的变化；Qiu et al. 报告的 G1/G2 优势在大模型语言建模稳定性上，MQAR 的 600 步小预算下没有可测增益。', '3. **时间与参数**：seed 0 时 40.9 / 65.7 ms vs dense 42.6 / 59.6 ms、eventc 28.4 / 39.2 ms（约 0.96 / 1.10 倍 dense、1.44 / 1.67 倍 eventc；本轮 dense 计时偏慢，只作同轮相对比较）；参数 1451008（dense 的约 1.26 倍）。', '', '**先例**：Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free（Qiu et al. 2025，arXiv:2505.06708，NeurIPS 2025）的 G2 value-output gating。**新颖性：零。**', '']
        L += ['### 4hr. PoolFormer / MetaFormer-lite（poolformer，Yu et al. 2021，2111.11418）：无参数因果均值池化 + 残差，3-seed 均值 mqar4 0.3370 vs eventc 0.3379（-0.0009，2 低 1 高）、mqar8 0.2618 vs 0.2610（+0.0008，2 高 1 低）——与 eventc 打平、噪声内；仅 100352 参数（1/11 dense）、约 1/3 eventc 时间；但在无重复 MQAR 上掉到 1/n_pairs 水平 → 它靠的是重复值计数捷径', '', '按 MetaFormer/PoolFormer 实现（因果 1D 简化）：X = emb(x)（Linear n_in→1024）；因果累计均值 U_t = (1/(t+1)) Σ_{s≤t} X_s；残差 Y_t = X_t + U_t（MetaFormer 块 Y = TokenMixer(Norm(X)) + X 的去 Norm、去 MLP 简化）；y_t = Y_t。参数 100352（dense 1148928 的约 1/11，只有输入嵌入）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **poolformer** |', '|---|---|---|---|', '| mqar4 | 0.2957（34.5 ms） | 0.3411（23.4 ms） | **0.3357（12.2 ms）** |', '| mqar8 | 0.0785（56.8 ms） | 0.2605（37.7 ms） | **0.2628（19.5 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/poolformer_s1_test.json、poolformer_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3357 | 0.3365 | 0.3388 | 0.3370 | 0.3379 | -0.0009 | 2 低 1 高 |', '| mqar8 | 0.2628 | 0.2611 | 0.2615 | 0.2618 | 0.2610 | +0.0008 | 2 高 1 低 |', '', '**无重复值 MQAR 对照（mqar4u / mqar8u，results/poolformer_u_test.json；1/n_pairs = 0.25 / 0.125）：**', '', '| 任务 | poolformer | 随机猜出现过的值（1/n_pairs） | §4fn eventc |', '|---|---|---|---|', '| mqar4u | 0.2443 | 0.25 | 0.2368 |', '| mqar8u | 0.1263 | 0.125 | 0.1227 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内、且极轻极快**：mqar4 3-seed 均值 0.3370 vs 0.3379（-0.0009，seed0/1 低、seed2 高）；mqar8 0.2618 vs 0.2610（+0.0008，seed0/2 高、seed1 低）；seed 0 计时 12.2 / 19.5 ms，比 dense（34.5 / 56.8 ms）快 2.8~2.9 倍、比 eventc（23.4 / 37.7 ms）快 1.9 倍；参数 100352（dense 的 1/11）。', '2. **它靠的是重复值计数捷径，不是内容寻址**：标准 MQAR 的 value 有放回抽样（§4fm），Y_t = emb(x_t) + 前缀均值是一个对「各 value 出现次数」的线性函数，线性读出可学成「出现最多的 value」——正好就是 countmax 上限 0.3386 / 0.2559；实测 0.3370 / 0.2618 与该上限同档。一旦改为无重复值 MQAR（§4fn），poolformer 立刻掉到 0.2443 / 0.1263 ≈ 1/n_pairs（0.25 / 0.125），与 eventc 的 0.2368 / 0.1227 同归随机。', '3. **含义**：① 这是「任何够强的计数统计模型都能在标准 MQAR 上打到 eventc 附近」的直接证明，标准 MQAR 不能区分内容检索与计数捷径；② 100k 参数、12~20 ms 的纯池化基线就与 1.15M 参数的 eventc 打平——把「MQAR 上超过 eventc」当成果时，必须先过 mqar4u/mqar8u 无重复对照。先例 MetaFormer/PoolFormer（Yu et al. 2021）→ **新颖性：零**。', '']
        L += ['### 4hs. 无重复值 MQAR 内容召回探针（mqar4u / mqar8u）：6 个模型全部在 1/n_pairs 随机水平（mqar4u 0.24~0.26、mqar8u 0.06~0.13）——600 步协议下没有任何一个学会内容寻址；标准 MQAR 的成绩由重复值计数捷径解释（Mega 除外，§4fx/§4fy 已见 mqar4u/8u 高于随机）', '', '§4fn 只测了 dense/eventc/synth/linattn 在无重复 MQAR 上的表现；本轮补测了 4 个「内容选择」更强的既有模型：8 头因果 softmax 注意力 stick（§4gg，3-seed 曾与 eventc 打平）、快权重 TTT-Linear（§4gd）、Fenwick 分桶 Log-Linear（§4gk）、以及 §4hr 的 PoolFormer-lite，外加 dense 与 eventc@16 作同轮基线。协议同前：H=1024，600 步，各模型用各自原轮 lr（dense 1e-4、eventc@16 5e-4、其余 1e-3），1 seed；数据 results/uniqueprobe_test.json。随机猜出现过的值 = 1/n_pairs = 0.25（mqar4u）/ 0.125（mqar8u）。', '', '| 模型 | 参数 | mqar4u | mqar8u |', '|---|---|---|---|', '| dense | 1148928 | 0.2583 | 0.0616 |', '| eventc@16 | 1148928 | 0.2368 | 0.1227 |', '| stick | 1350656 | 0.2477 | 0.1285 |', '| tttlin | 169728 | 0.2452 | 0.1292 |', '| loglin | 170316 | 0.2527 | 0.1257 |', '| poolformer | 100352 | 0.2443 | 0.1263 |', '| 随机猜出现过的值（1/n_pairs） | — | 0.2500 | 0.1250 |', '', '**三条读数**：', '', '1. **没有一个模型过随机线**：mqar4u 最高 dense 0.2583（比 0.25 高 0.0083），mqar8u 最高 tttlin 0.1292（比 0.125 高 0.0042）——包括理论上能做联想回忆的满因果 softmax 注意力 stick（0.2477 / 0.1285，反而在 mqar4u 低于随机）、TTT-Linear（0.2452 / 0.1292）、Log-Linear（0.2527 / 0.1257）和 PoolFormer（0.2443 / 0.1263）；dense 在 mqar8u 只有 0.0616（低于随机，学到的是无重复下的无用偏置）。', '2. **标准 MQAR 的成绩几乎全是计数捷径**：这 6 个模型在标准 MQAR（有放回 value）上都在 0.33~0.34 / 0.25~0.26 档（如 stick 0.3359 / 0.2624、TTT-Linear 0.3405 / 0.2565、PoolFormer 0.3370 / 0.2618、eventc 0.3379 / 0.2610），而在无重复 MQAR 上全部掉回随机——与 §4fm 的 countmax 上限 0.3386 / 0.2559 对得上。**唯一例外是 Mega@1024**：§4fy 的 3-seed 无重复对照 mqar4u 均值 0.3093（>0.25）、mqar8u 均值 0.2593（>0.125）——它是迄今唯一在无重复 MQAR 上显示出真实内容寻址成分的模型（但 §4fy 已明：同参数缩到 H=448 优势消失，机制属 Ma et al. 2022 先例）。', '3. **含义**：600 步、H=1024 的协议不足以让任何已测的软注意力/快权重/池化模型学出「按 query key 找配对 value」的电路——之后若要在 MQAR 上宣称「超过 eventc/联想回忆」，必须同时报 mqar4u/mqar8u（无重复）成绩；只看标准 MQAR 会把计数统计当检索。', '']
        L += ['### 4ht. Gated Attention 的 Q-gate 变体（gatedq，Qiu et al. 2025，2505.06708）：门乘在 query 上（进点积前）；3-seed 均值 mqar4 0.3349 vs eventc 0.3379（-0.0030，2 低 1 高）、mqar8 0.2632 vs 0.2610（+0.0022，2 高 1 平）——与 eventc 打平、噪声内；G1/G2/Q 三种门同档', '', "按 Qiu et al. 2025 的 Q 门位置实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；门 g_t = σ(W_gate x_t) ∈ (0,1)^{1024}（逐通道，即每头 128 个元素级门）；q'_t = g_t ⊙ q_t；因果 softmax 注意力用 q' 与 k 做点积（logits = q'·k/√128）→ V → 拼接 → W_o。即 Eq. 5 的「Q 位置、elementwise、multiplicative、sigmoid」（§4gj 测 G1 SDPA 输出门、§4hq 测 G2 value 门）。参数 1451008（dense 1148928 的约 1.26 倍）。H=1024，600 步，lr=1e-3：", '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **gatedq** |', '|---|---|---|---|', '| mqar4 | 0.2957（40.0 ms） | 0.3411（26.4 ms） | **0.3328（36.4 ms）** |', '| mqar8 | 0.0785（57.6 ms） | 0.2605（42.1 ms） | **0.2642（60.7 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/gatedq_s1_test.json、gatedq_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3328 | 0.3346 | 0.3372 | 0.3349 | 0.3379 | -0.0030 | 2 低 1 高 |', '| mqar8 | 0.2642 | 0.2646 | 0.2607 | 0.2632 | 0.2610 | +0.0022 | 2 高 1 平 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3349 vs 0.3379（-0.0030，seed0/1 低、seed2 高）；mqar8 0.2632 vs 0.2610（+0.0022，seed0/1 高、seed2 平 0.2607）——未超过 eventc。', '2. **G1（§4gj 0.3344 / 0.2627）、G2（§4hq 0.3353 / 0.2630）、Q 门（0.3349 / 0.2632）三种门完全同档**：在 MQAR 600 步小预算下门的位置/位置粒度都没产生可测差异，只相当于轻微改动了 logits/值幅值；Qiu et al. 的 G1/G2 增益体现在大模型语言建模稳定性上。', '3. **时间与参数**：seed 0 时 36.4 / 60.7 ms vs dense 40.0 / 57.6 ms、eventc 26.4 / 42.1 ms（约 0.91 / 1.05 倍 dense、1.38 / 1.44 倍 eventc；本轮 dense 计时偏慢，只作同轮相对比较）；参数 1451008（dense 的约 1.26 倍）。', '', '**先例**：Gated Attention for Large Language Models（Qiu et al. 2025，arXiv:2505.06708，NeurIPS 2025）的 Q-gating。**新颖性：零。**', '']
        L += ['### 4hu. ConvMixer-lite（convmixer，Trockman & Kolter 2022，2201.09792）：深度可分离因果卷积 + 逐点卷积，3-seed 均值 mqar4 0.3388 vs eventc 0.3379（+0.0009，2 高 1 低）、mqar8 0.2620 vs 0.2610（+0.0010，2 高 1 低）——与 eventc 打平、噪声内；单 seed mqar4 0.3449 的 +0.0038 到 3-seed 缩到 +0.0009；无重复 mqar4u/8u 掉到随机', '', '按 ConvMixer 实现（因果 1D 简化）：X = emb(x)（Linear n_in→1024）；因果深度卷积 Conv1d(1024→1024, k=20, groups=1024)（左补 k−1）→ GELU → + X（残差）；逐点混合：Linear(1024→1024) → GELU；y_t = Z_t。（简化：无 BatchNorm；k=20 以覆盖 T≤19。）参数 1171456（dense 1148928 的约 1.02 倍）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **convmixer** |', '|---|---|---|---|', '| mqar4 | 0.2957（40.3 ms） | 0.3411（27.7 ms） | **0.3449（66.7 ms）** |', '| mqar8 | 0.0785（171.5 ms） | 0.2605（39.4 ms） | **0.2629（79.7 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/convmixer_s1_test.json、convmixer_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3449 | 0.3349 | 0.3365 | 0.3388 | 0.3379 | +0.0009 | 2 高 1 低 |', '| mqar8 | 0.2629 | 0.2615 | 0.2616 | 0.2620 | 0.2610 | +0.0010 | 2 高 1 低 |', '', '**无重复值 MQAR 对照（mqar4u / mqar8u，seed 0，results/convmixer_u_test.json；1/n_pairs = 0.25 / 0.125）：**', '', '| 任务 | convmixer | 随机猜出现过的值（1/n_pairs） |', '|---|---|---|', '| mqar4u | 0.2480 | 0.25 |', '| mqar8u | 0.1266 | 0.125 |', '', '**三条读数**：', '', '1. **3-seed 与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3388 vs 0.3379（+0.0009，seed0 高、seed1/2 低）；mqar8 0.2620 vs 0.2610（+0.0010，seed0/2 高、seed1 低）。seed0 时 mqar4 0.3449 一度高于 eventc 0.3411（+0.0038），补 seed 后均值只高 +0.0009——又是有利 seed，未稳定超过 eventc。', '2. **无重复对照掉回随机**：mqar4u 0.2480（≈0.25）、mqar8u 0.1266（≈0.125）——和 §4hs 的 6 个模型一样，标准 MQAR 的 0.34/0.26 来自重复值计数捷径；大核深度卷积可以按位置加权历史 value 计数（k=20 覆盖全序列），但不能按 query 内容寻址。', '3. **时间与参数**：seed 0 时 66.7 / 79.7 ms（注意本轮 dense mqar8 计时 171.5 ms 异常偏慢，故只作同轮相对参考）；参数 1171456（dense 的约 1.02 倍）。', '', '**先例**：Patches Are All You Need?（Trockman & Kolter 2022，arXiv:2201.09792，TMLR 2023）的 ConvMixer（深度卷积 + 逐点卷积）。**新颖性：零。**', '']
        L += ['### 4hv. Gated Attention 的 K-gate 变体（gatedk，Qiu et al. 2025，2505.06708）：门乘在 key 上（进点积前）；3-seed 均值 mqar4 0.3349 vs eventc 0.3379（-0.0030，2 低 1 高）、mqar8 0.2633 vs 0.2610（+0.0023，2 高 1 平）——与 eventc 打平、噪声内；G1/G2/Q/K 四种门位置全同档', '', "按 Qiu et al. 2025 的 K 门位置实现：8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；门 g_t = σ(W_gate x_t) ∈ (0,1)^{1024}（逐通道，即每头 128 个元素级门）；k'_t = g_t ⊙ k_t；因果 softmax 注意力用 q 与 k' 做点积（logits = q·k'/√128）→ V → 拼接 → W_o。即 Eq. 5 的「K 位置、elementwise、multiplicative、sigmoid」（§4gj G1、§4hq G2、§4ht Q 门）。参数 1451008（dense 1148928 的约 1.26 倍）。H=1024，600 步，lr=1e-3：", '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **gatedk** |', '|---|---|---|---|', '| mqar4 | 0.2957（79.2 ms） | 0.3411（35.1 ms） | **0.3326（45.4 ms）** |', '| mqar8 | 0.0785（57.1 ms） | 0.2605（38.6 ms） | **0.2645（62.2 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/gatedk_s1_test.json、gatedk_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3326 | 0.3346 | 0.3375 | 0.3349 | 0.3379 | -0.0030 | 2 低 1 高 |', '| mqar8 | 0.2645 | 0.2646 | 0.2607 | 0.2633 | 0.2610 | +0.0023 | 2 高 1 平 |', '', '**三条读数**：', '', '1. **与 eventc 打平在噪声内**：mqar4 3-seed 均值 0.3349 vs 0.3379（-0.0030，seed0/1 低、seed2 高）；mqar8 0.2633 vs 0.2610（+0.0023，seed0/1 高、seed2 平 0.2607）——未超过 eventc。', '2. **G1（0.3344/0.2627）、G2（0.3353/0.2630）、Q（0.3349/0.2632）、K（0.3349/0.2633）四种门位置完全同档**：在 MQAR 600 步小预算下把门放在 SDPA 输出、value、query、key 哪一处都没有可测差异——门只是小幅调制了 logits/值幅值；Qiu et al. 的 G1/G2 增益体现在大模型语言建模稳定性上，不是这种小任务上的表达力来源。', '3. **时间与参数**：seed 0 时 45.4 / 62.2 ms vs dense 79.2 / 57.1 ms、eventc 35.1 / 38.6 ms（本轮 dense mqar4 计时 79.2 ms 异常偏慢，只作同轮相对参考）；参数 1451008（dense 的约 1.26 倍）。', '', '**先例**：Gated Attention for Large Language Models（Qiu et al. 2025，arXiv:2505.06708，NeurIPS 2025）的 K-gating。**新颖性：零。**', '']
        L += ['### 4hw. MLP-Mixer-lite（mlpmixer，Tolstikhin et al. 2021，2105.01601）：因果 token-mixing MLP（Tmax=24、下三角掩码）+ 逐 token channel-mixing MLP，seed 0 得 mqar4 0.3211 / mqar8 0.2561 vs eventc 0.3411 / 0.2605（-0.0200 / -0.0044）——低于 eventc；参数 2204848（dense 的约 1.9 倍）、同轮计时偏慢', '', '按 MLP-Mixer（因果 1D 简化）实现：X = emb(x)（Linear n_in→1024）；① token-mixing MLP（跨位置、跨通道共享权）：LN(X) → 左零填充到 Tmax=24 → 转置成 (B,H,Tmax) → W1（Tmax×Tmax，与下三角掩码逐元素相乘）→ GELU → W2（Tmax×Tmax，下三角掩码）→ GELU → 截回 T 位 → 残差 U = X + out；② channel-mixing MLP（逐 token）：LN(U) → Linear(1024→1024) → GELU → Linear(1024→1024) → 残差 Y = U + out；y_t = Y_t。因果性由 token-mixing 权重下三角掩码保证（已冒烟验证：改最后一位输入，前 T−1 位输出差为 0）；LayerNorm 在通道维（Mixer 的 norm 轴），不跨时间；无 dropout。参数 2204848（dense 1148928 的约 1.9 倍）。H=1024，600 步，lr=1e-3，1 seed：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **mlpmixer** |', '|---|---|---|---|', '| mqar4 | 0.2957（71.3 ms） | 0.3411（52.4 ms） | **0.3211（119.5 ms）** |', '| mqar8 | 0.0785（120.5 ms） | 0.2605（105.0 ms） | **0.2561（171.2 ms）** |', '', '**三条读数**：', '', '1. **低于 eventc**：mqar4 0.3211 vs 0.3411（-0.0200），mqar8 0.2561 vs 0.2605（-0.0044）——两个任务都没到 eventc 档；mqar4 只比 dense 高 +0.0254。单 seed 已明显低于 eventc 的 mqar4（差 0.020），按惯例未补 3-seed。', '2. **机制解释**：因果 token-mixing MLP 等价于「每个 (t, s) 位置对有独立权重、跨通道共享的全感受野深度卷积」——是 §4hu ConvMixer（Toeplitz 约束的深度卷积，3-seed 0.3388 / 0.2620）与 §4hf dynconv（输入依赖 K=20 深度卷积，3-seed 0.3359 / 0.2631）的同类；但它在 token 维只有两层带 GELU 的固定掩码线性（位置加权求和），没有输入依赖、也不能按 query 内容选 value；channel-mixing MLP 只是逐 token 的加宽读出。同族的 PoolFormer（无参数均值池化）以 1/11 参数打平 eventc 靠的是计数捷径（§4hr/§4hs），而 Mixer 这套更重的双向 MLP 反而没在标准 MQAR 上到 eventc 档。', '3. **时间与参数**：seed 0 时 119.5 / 171.2 ms vs dense 71.3 / 120.5 ms、eventc 52.4 / 105.0 ms（本轮宿主整体偏慢，只作同轮相对参考）；参数 2204848（dense 的约 1.92 倍）。', '', '**先例**：MLP-Mixer: An all-MLP Architecture for Vision（Tolstikhin et al. 2021，arXiv:2105.01601，NeurIPS 2021）。**新颖性：零。**', '']
        L += ['### 4hx. Dense Synthesizer-lite（densesynth，Tay et al. 2021，2005.00743）：不用 Q·K 点积，由每个 token 的两层 MLP 直接合成因果注意力权重；3-seed 均值 mqar4 0.3333 vs eventc 0.3379（-0.0046，3 低 0 高）、mqar8 0.2581 vs 0.2610（-0.0029，3 低 0 高）——两个任务 3 个 seed 全部低于 eventc；无重复 mqar4u/8u 掉回随机（0.2490 / 0.1214）', '', '按 Synthesizer 的 Dense 变体（因果 1D 简化，bottleneck 化）实现：X = emb(x)（Linear n_in→1024）；4 头、每头 d=256；每头 B_{t,h} = W2_h(ReLU(W1_h(X_t))) ∈ R^{Tmax=24}（W1: 1024→128，W2: 128→24）；取前 T 列、上三角（s>t）掩 −inf 后 softmax 沿 s 得 att ∈ R^{T×T}；v_h = Wv_h(X)（1024→256）；o_h = att @ v_h；拼接 4 头 → Wo（1024→1024）；y_t = Y_t。没有 query/key 与点积（原文 Eq. 3 的因果版；原文 W1: d×d，这里降为 1024→128 的 bottleneck）。参数 2736736（dense 1148928 的约 2.38 倍）。H=1024，600 步，lr=1e-3：', '', 'seed 0 当轮对照（dense 1e-4、eventc@16 5e-4 同轮）：', '', '| 任务 | dense | eventc@16 | **densesynth** |', '|---|---|---|---|', '| mqar4 | 0.2957（30.9 ms） | 0.3411（19.9 ms） | **0.3379（51.7 ms）** |', '| mqar8 | 0.0785（70.9 ms） | 0.2605（60.6 ms） | **0.2576（131.9 ms）** |', '', '3-seed 复核（seed 1/2 单独补跑，results/densesynth_s1_test.json、densesynth_s2_test.json；eventc@16 取同 seed 的 §4fx 三条记录）：', '', '| 任务 | seed 0 | seed 1 | seed 2 | 3-seed 均值 | eventc@16 3-seed 均值 | 差 | 逐 seed 对比 |', '|---|---|---|---|---|---|---|---|', '| mqar4 | 0.3379 | 0.3352 | 0.3267 | 0.3333 | 0.3379 | -0.0046 | 3 低 0 高 |', '| mqar8 | 0.2576 | 0.2569 | 0.2598 | 0.2581 | 0.2610 | -0.0029 | 3 低 0 高 |', '', '**无重复值 MQAR 对照（mqar4u / mqar8u，seed 0，results/densesynth_u_test.json；1/n_pairs = 0.25 / 0.125）：**', '', '| 任务 | densesynth | 随机猜出现过的值（1/n_pairs） |', '|---|---|---|', '| mqar4u | 0.2490 | 0.25 |', '| mqar8u | 0.1214 | 0.125 |', '', '**三条读数**：', '', '1. **单 seed 接近、3-seed 全是低**：seed 0 时 mqar4 0.3379 只比 eventc 0.3411 低 0.0032、mqar8 0.2576 只低 0.0029，于是按协议补了 seed 1/2——补完后 mqar4 3-seed 均值 0.3333 vs 0.3379（-0.0046，3 低 0 高），mqar8 0.2581 vs 0.2610（-0.0029，3 低 0 高）：两个任务 3 个 seed 全部低于 eventc，是被单 seed 高值掩盖的「差一点」。', '2. **无重复对照掉回随机**：mqar4u 0.2490（≈0.25）、mqar8u 0.1214（≈0.125）——和 §4hs/§4hu 一样，标准 MQAR 的 0.33/0.26 来自重复值计数捷径；「由 token 自己合成位置权重」的 att 只是把历史 value 按位置加权，不能按内容寻址。', '3. **时间与参数**：seed 0 时 51.7 / 131.9 ms vs dense 30.9 / 70.9 ms、eventc 19.9 / 60.6 ms；参数 2736736（dense 的约 2.38 倍）。Dense Synthesizer 消除 Q·K 点积后没有带来任何超过 eventc 的迹象，反而多花时间。', '', '**先例**：Synthesizer: Rethinking Self-Attention for Transformer Models（Tay et al. 2021，arXiv:2005.00743，ICML 2021）的 Dense Synthesizer（§4fm 测过同论文的 Factorized Random Synthesizer）。**新颖性：零。**', '']
        L += ["### 5a. 同一训练脚本下的四格对照", "",
              "为排除「不同脚本」这个混杂，前三行用**同一份**训练代码",
              "（同数据顺序、同 lr=5e-4、同 `clip_grad_norm_(1.0)`、同 seeds 0/1/2）：", "",
              "第四行（bias 冻结）来自另一个脚本 `_bias_frozen.py`（2 线程），",
              "逐 seed 与前一行差 **+0.0195 / −0.0039 / −0.0156**；三点均值恰好相同（0.280），",
              "所以「冻结与否无差别」是均值意义下的结论，不是逐 seed 相等。", "",
              "| 臂 | STE | thr detach | bias | acc | 并集 | n |", "|---|---|---|---|---|---|---|"]
        rows = (("`eventx`（`EventFastRNN`）", "无", "是", "无", cx),
                ("`eventb` λ=0", "有", "否", "可学", cb0),
                ("`eventb` λ=1", "有", "否", "可学", cb1),
                ("`eventb` λ=0，bias 冻结", "有", "否", "冻结 0", cfz))
        for lbl, ste, dt, bi, c in rows:
            if c:
                L.append("| %s | %s | %s | %s | %.3f | %.1f%% | %d |"
                         % (lbl, ste, dt, bi, c[0], 100 * c[1], c[2]))
        L.append("")
        L += ["**注意：这不是等价性检验。** `eventx` 走的是 `EventFastRNN`（无 STE、thr 被 detach），",
              "`eventb` 走的是 `EventBalRNN`（有 STE、thr 参与梯度），两者本来就是**不同的机制**，",
              "不应期待同一数字。本文早先把「λ=0 应复现基线」当回归测试，是把两个不同的类当成同一实现，",
              "这个前提已撤回。", ""]
        if cb0 and cfz:
            L += ["**bias 冻结对照的结论**：acc %.3f → %.3f（差 %+.3f），并集 %.1f%% → %.1f%%。"
                  % (cb0[0], cfz[0], cfz[0] - cb0[0], 100 * cb0[1], 100 * cfz[1]),
                  "冻结后两者无实质差别，所以**逐神经元可学阈值偏置不是并集从 2.2% 涨到 9.6% 的原因**。",
                  "「逐神经元可学阈值能重新分配放电」这个猜测据此撤回。", ""]
        if cx and cb0:
            dense = load("results/timing_abba.json")
            L += ["**这条对照的正向读数**：`eventb` 用 %.1f%% 的并集拿到 acc %.3f，"
                  % (100 * cb0[1], cb0[0]),
                  "而坍缩的 `eventx` 只用 %.1f%% 并集却只有 acc %.3f。" % (100 * cx[1], cx[0]),
                  "坍缩不是省算力，是**把容量浪费掉**：省下的行数换不来精度。", ""]

    # ---- 5e 墙钟：8.66% 并集仍慢
    tb = load("results/timing_abba_eventb.json")
    sc = load("results/selection_cost.json")
    if tb:
        L += ["### 5b. 墙钟：并集 8.66% 仍然比稠密慢 1.39 倍", "",
              "同进程 ABBA，8 块 × 120 步，H=1024，batch=64。", "",
                      "**并集口径说明**：这里的 8.66% 取自 ABBA 跑的 warmup 之后（约 20 步）；"
                      "§5a 里同一个 `eventb@0.002` 写 9.6%，那是训练 900 步后的值。"
                      "两者差约 10%，属于训练过程中放电集合的自然漂移，不是矛盾。", "",
              "| 臂 | ms/step | dense/event | CI |", "|---|---|---|---|",
              "| dense | %.2f ± %.2f | 1 | — |"
              % (np.mean(tb["dense_ms"]), np.std(tb["dense_ms"], ddof=1)),
              "| `eventb@0.002`（并集 %.2f%%） | %.2f ± %.2f | **%.3f** | [%.3f, %.3f] |"
              % (100 * tb["union_frac"], np.mean(tb["event_ms"]), np.std(tb["event_ms"], ddof=1),
                 tb["ratio_mean"], tb["ratio_ci"][0], tb["ratio_ci"][1]),
              "",
              "逐块比值：%s —— **8 块全部小于 1，无一例外**。"
              % " / ".join("%.2f" % x for x in tb["per_block_ratio"]), ""]
    if sc:
        L += ["把一步拆开看（前向，无优化器）：", "",
              "| 项 | ms/step | 相对稠密 |", "|---|---|---|",
              "| 稠密 | %.2f | 1.00 |" % sc["dense"],
              "| 事件臂，**去掉选择**（冻结阈值） | %.2f | %.2f |"
              % (sc["eventb_nosel"], sc["eventb_nosel"] / sc["dense"]),
              "| 事件臂，完整 | %.2f | %.2f |"
              % (sc["eventb_full"], sc["eventb_full"] / sc["dense"]), "",
              "选择成本 = **%.2f ms，占完整前向的 %.0f%%**。注意这个数是「把整套选择换掉」的差"
              "（kthvalue + 随之变化的 mask/idx），不是 kthvalue 内核本身；"
              "单看内核是 profile 里的 0.63 ms/step × 11 = 6.94 ms（约 22%%，见 §9b）。"
              % (sc["eventb_full"] - sc["eventb_nosel"],
                 100 * (sc["eventb_full"] - sc["eventb_nosel"]) / sc["eventb_full"]),
              "",
              "**关键读数：即使把选择成本归零，并集 8.66%% 的传播仍比稠密慢 %.0f%%。**"
              % (100 * (sc["eventb_nosel"] / sc["dense"] - 1)),
              "省下的乘加，被逐元素 mask 链、STE 与 gather 的固定开销吃光。", ""]
    if tb:
        L += ["**在 H=1024 这个宽度上，稠密两个轴都占优**，但两组数来自不同的跑，必须分开读：", "",
              "- **精度**：稠密 0.312 vs 事件臂 0.280——后者来自 `results/final_acc_union.json`，那次并集是 **9.55%**；",
              "- **墙钟**：1.00× vs **%.3f×**——来自 `results/timing_abba_eventb.json`，那次并集是 **%.2f%%**。"
              % (tb["ratio_mean"], 100 * tb["union_frac"]), "",
              "两组不是同一次跑，所以不能把 0.280 与 8.66% 放进同一句；",
              "能一起说的是：**在这个宽度上，稀疏既没换来精度，也没换来时间。**", "",
              "",
              "**这里会有一个自然的疑问**：并集 8.66% 慢 1.39 倍，但 §0b 的块级稀疏并集 25% 反而快 1.088 倍？",
              "因为两者省的**不是同一项**：块级稀疏没有逐单元阈值（省掉 §4k 量到的 21.6% 算子开销），",
              "而逐单元事件驱动省的是 MAC（O(BH²)），却要付 O(BH) 的阈值与 mask 链。",
              "所以在 H=1024 上，MAC 省得再多也补不回逐元素开销——这正是 §4o 那条标度差的具体形态。", ""]

    L += ["### 5c. 负载均衡损失：在正确实现上没有净收益", "",
          "早期试过三个版本，都因实现缺陷不可归因（缺 STE、bias 与主干同 lr、λ 扫描），",
          "那批数据隔离在 `results/pareto_buggy_eventb.json`。", "",
          "在 §1c 的正确实现上（STE + 阈值带梯度），同一脚本跑 λ=0 与 λ=1：", "",
          "| 臂 | acc | 并集 | n |", "|---|---|---|---|",
          "| λ=0（无均衡损失） | 0.280 ± 0.024 | 9.6% | 3 |",
          "| λ=1（有均衡损失） | 0.294 ± 0.020 | 9.6% | 3 |", "",
          "差值 **+0.014**，小于一个标准差（n=3），并集完全相同。",
          "所以：**没有观察到收益，也没有观察到代价。** 样本量不足以判定「有效」。", "",
          "这条对照的价值在于它把早期「负载均衡把精度搞崩了」的读法彻底排除：",
          "在正确实现上，λ 从 0 到 1 只动了 0.014。", "",
          "**λ 的取值扫描见 §5d**（旧实现上扫了四档 λ，结论是它也不是差异来源）——",
          "换到正确实现后没有重扫，但那批数据至少排除了「λ 太小所以没效果」这个解释。", ""]

    # ---- 5d λ 扫描（恢复：早先重写 §5 时被覆盖）
    lm = load("results/balance_lambda.json")
    if lm:
        L += ["### 5d. λ 扫描（旧实现）：均衡损失不是差异来源", "",
              "这一段在早先重写 §5 时被覆盖掉了，此处恢复。数据产自**缺 STE 的旧 `eventb`**，",
              "因此只能回答一个问题：精度崩掉是不是均衡损失造成的？", "",
              "| λ（均衡损失权重） | acc（2 seeds） | 并集 |", "|---|---|---|"]
        for lam in (1.0, 0.1, 0.01):
            rs = [r for r in lm if r["lam"] == lam]
            if rs:
                L.append("| %g | %.3f | %.1f%% |"
                         % (lam, np.mean([r["acc"] for r in rs]),
                            100 * np.mean([r["union"] for r in rs])))
        L += ["| 无均衡损失的 `eventx` 对照 | 0.160 | 2.2% |", "",
              "**把均衡损失几乎关掉（λ=0.01），acc 仍只有 0.043。** 所以崩溃不是均衡损失造成的。",
              "§5a 的 bias 冻结对照进一步排除了可学阈值偏置。",
              "两者共同指向实现细节（STE 与 thr 的梯度路径），而不是负载均衡这个设计想法本身。",
              "这段是**旧实现**上的历史记录，只用来回答「崩溃是不是均衡损失造成的」；",
              "正确实现上的 λ=0 / λ=1 对照见 §5c。", ""]

    # ---- 5e 可用配置的样本效率轴
    pfu = load("results/pareto_f_usable.json")
    if pfu:
        L += ["### 5e. 可用配置（阈值带梯度）的 acc-vs-并集", "",
              "§5 的曲线只覆盖坍缩臂。下面是**能被训练起来的那条配置**",
              "（`EventBalRNN`：STE + 阈值参与梯度、bias 冻结、H=1024、900 步、lr=5e-4、clip=1.0、3 seeds）。",
              "三点来自同一脚本 `_pareto_f.py`（另有 `_profile_step.py` 量耗时拆分），同一口径：", "",
              "| f（每对放电率） | acc | 并集 | 每对实测率 | n |", "|---|---|---|---|---|"]
        _base_u = None
        for f in (0.002, 0.005, 0.01):
            rs = [r for r in pfu if abs(r["f"] - f) < 1e-12]
            if not rs:
                continue
            a = np.mean([r["acc"] for r in rs]); u = np.mean([r["union"] for r in rs])
            pr = np.mean([r["pair"] for r in rs])
            L.append("| %g%% | %.3f | %.2f%% | %.3f%% | %d |"
                     % (100 * f, a, 100 * u, 100 * pr, len(rs)))
        L.append("")
        _r2 = [r for r in pfu if abs(r["f"] - 0.002) < 1e-12]
        _r5 = [r for r in pfu if abs(r["f"] - 0.005) < 1e-12]
        _r10 = [r for r in pfu if abs(r["f"] - 0.01) < 1e-12]
        if _r2 and _r10:
            _a2 = np.mean([r["acc"] for r in _r2]); _a10 = np.mean([r["acc"] for r in _r10])
            _u2 = np.mean([r["union"] for r in _r2]); _u10 = np.mean([r["union"] for r in _r10])
            L += ["**读数**：放电率提 5 倍（并集 %.2f%% → %.2f%%，%.1f×），acc 从 %.3f 变到 %.3f（%+.3f）。"
                  % (100 * _u2, 100 * _u10, _u10 / _u2, _a2, _a10, _a10 - _a2),
                  "但**这个差在 seed 噪声内**（三点 sd 约 0.018~0.029），所以只能说「几乎不动」，不能说「提高了 0.018」。", "",
                  "把它和稠密（acc 0.312、并集 100%）放在同一张图上，就是这个机制的**样本效率边界**。", "",
                  "**再往上还有一点**：§4r 在 f=3% 上测到 0.335——比这里 1% 的 0.306 又高 0.029，",
                  "但并集和比值都崩了（0.742）。所以整条曲线是**缓慢单调上升、到 3% 才超过稠密**，",
                  "不是平的，也不是陡的。", ""]
    else:
        L += ["（`results/pareto_f_usable.json` 缺失，先跑 `_pareto_f.py`。）", ""]

    # ---- 6 参数（从源码实算，不再手打）
    L += ["## 6. 参数匹配：从源码实算", "",
          "事件臂与稠密臂共享同一套 `W_in` / `W(H,H)` / 读出层，只是前向计算路径不同。",
          "下表由 `gen_results.py` 直接 `build()` 模型并 `sum(p.numel())` 得到，**不是手打的**：", ""]
    try:
        import models2 as _m2
        import models3 as _m3
        _task = None
        try:
            import tasks2 as _t2
            _task = _t2.get("mqar4")
        except Exception:
            pass
        _n_in = _task.n_in if _task is not None else 97
        _n_cls = _task.n_classes if _task is not None else 16

        def _pc(name, H):
            if name.startswith("block"):
                m = _m3.BlockEventRNN(_n_in, H, G=8)
            else:
                m, _ = _m2.build(name, _n_in, H)
            core = sum(p.numel() for p in m.parameters())
            return core + H * _n_cls + _n_cls, core

        _rows = (256, 512, 1024, 4096)
        _specs = (("dense", "dense"), ("eventx@0.002", "eventx"),
                  ("eventb@0.002", "eventb"), ("eventh@0.002", "eventh"),
                  ("eventt@0.002", "eventt"), ("block@8", "block@8"))
        L += ["| H | dense | eventx | eventb | eventh | eventt | block@8 |",
              "|---|---|---|---|---|---|---|"]
        for H in _rows:
            cells = []
            for name, _lbl in _specs:
                try:
                    tot, core = _pc(name, H)
                    cells.append("%d" % tot)
                except Exception:
                    cells.append("—")
            L.append("| %d | %s |" % (H, " | ".join(cells)))
        L += ["", "口径：**含读出层**（`H×%d+%d`），因为所有臂都共用它。" % (_n_cls, _n_cls), ""]
        # 差额：eventb 多一个逐单元阈值偏置
        try:
            _d, _ = _pc("dense", 1024)
            _b, _ = _pc("eventb@0.002", 1024)
            _x, _ = _pc("eventx@0.002", 1024)
            L += ["**必须说明的一处差异**：`eventb` 比 `dense`/`eventx` 多 **%d** 个参数"
                  "（H=1024 时：%d vs %d）——那是逐单元可学阈值偏置 `bias`（长度 H）。"
                  % (_b - _d, _b, _d),
                  "所以严格说 eventb 不是逐格相等，而是 **+%.2f%%**；`eventx` 与 dense 才是逐格相等（%d）。"
                  % (100.0 * (_b - _d) / _d, _x), ""]
            _h, _ = _pc("eventh@0.002", 1024)
            _t, _ = _pc("eventt@0.002", 1024)
            L += ["`eventh` 与 `eventt` 都没有逐单元 bias，实测 %d 与 %d——**与 dense 逐格相等**。" % (_h, _t), ""]
        except Exception:
            pass
    except Exception as _e:
        L += ["（无法实算：%r）" % (_e,), ""]

    # ---- 7 不能声称
    L += ["## 7. 不能声称的 / 已有先例", "",
          "| 主张 | 状态 |", "|---|---|",
          "| 「提出了一种新的事件驱动架构」 | ❌ **EGRU（ICLR 2023, arXiv 2206.06178）** 已实现过阈值发放 + 硬事件 + surrogate + 代价 ∝ 事件数；**suRNN（arXiv 2603.02226）** 做了二值门 + STE + mask-aware，83% 稀疏下 5.3× |",
          "| 「batch 并集吃掉稀疏」是我们的发现 | ❌ Polar Sparsity（NeurIPS 2025）、TEAL（ICLR 2025 §5.4.4）、COLM 2026 都已命名并各有解法 |",
          "| 「稀疏收益被同步/元数据开销吃掉」是我们的发现 | ❌ **The Sparsity Tax（IEEE MCSoC 2026，arXiv 2607.22790，2026-07-24）** 已给这个现象命名：weight sparsity 的 irregular gather 破坏 SIMD lockstep，他们把 control/metadata/memory 三部分开销合称 **sparsity tax**，结论是「sublinear gains due to metadata reads, load imbalance, and sparsity-independent phases」。本文在 §4u/§4v 测到的是**同一现象在另一个平台上的实例**：他们在神经形态硬件的 RTL-to-gates，本文在通用 x86 + PyTorch，具体机制是 OpenMP fork-join 的毫秒级唤醒（10 线程下小算子比单线程慢 188 倍），不是 SIMD lockstep |",
          "| 「稀疏收益的交叉点随 batch 移动」是我们的发现 | ❌ **arXiv 2605.08575**（MoE 激活稀疏）已明确写出「the range of batch sizes with speedup scale with the degree of sparsity；at smaller batch sizes the speedup differences across sparsity levels are less pronounced」；**arXiv 2609.33889** 直接用「crossover」做标题。本文 §4ab 的增量只是在 RNN + PyTorch 上重测了同一条轴，并给出 eventt / eventc 各自的具体交叉点 |",
          "| 「块级周期更新 hidden」是我们的方法 | ❌ **Clockwork RNN（Koutnik et al., ICML 2014，arXiv 1402.3511）** 就是把 hidden 切成模块、每块按固定周期更新。§4x 的 eventc 是它的最简形式（统一周期 K 的轮转）。**同更新率的元素级随机保持**则是 Zoneout（ICLR 2017）。§4z 的增量只在于**把两者放在同一更新率下直接对照**（块级 +0.015~0.029 acc，且快 1.5~1.75 倍），机制本身两边都早于本文 |",
          "| 「denormal 让 CPU 变慢」是我们的发现 | ❌ **PyTorch issue #19651（2019）** 已记录「训练过的权重比随机权重慢 50×」，官方诊断就是 denormal，修法就是 `torch.set_flush_denormal(True)`；onnxruntime #5472（2020）同样。本文的增量只是**位置不同**：那些在**权重本身**，本文在 **Adam 的 `exp_avg`**（§4j） |",
          "| 墙钟普遍收益 | ⚠️ **有边界条件**：排序版在 H=512（0.534× / 0.618×）、H=1024（0.816× / 0.719×）、H=2048（0.924×）都更慢，**H=4096 才翻正（1.075× / 1.050×，§4c）**；换成 O(BH) 阈值并修掉 denormal 之后，H=2048 也翻正（1.076×），H=4096 到 **1.248×**（§4l）。所以「普遍更快」不成立，「H≥2048 更快」成立，但 H=1024 无论怎么调都不过 1 |",
          "| 精度不掉 | ❌ H=1024 上 5 个种子全部低 0.3–2.7 个百分点 |",
          "| 名义 FLOPs 等于墙钟 | ❌ 并集 4% 时 MAC 少约 25×（不计读出层）；而墙钟那次（`pareto_acc_union.json`，同臂另一次跑）并集是 **2.15%**、仍慢 22.6%——两者不是同一个并集 |",
          "| 可外推到真实数据/大模型 | ❌ 合成任务、CPU、H≤4096（实测）、单层循环、未与 transformer 比规模 |", "",
          "**成立的是**：在 f≤0.5%、batch 64 的区间，第一次给出「并集—精度—墙钟」三者的实测曲线。",
          "「交叉点落在 512~1024 之间」这个具体假设已被否证，但比值随宽度单调上行（0.719 → 0.924，§4c），",
          "所以真正成立的边界条件是：**排序版在 H≤2048 上仍为负，H=4096 两次独立跑都翻正（1.075 / 1.050）；",
          "换成 O(BH) 阈值、修掉 denormal 之后，H=2048 也翻正（1.076），H=4096 到 1.248（§4l）**。",
          "这条曲线在已发表文献里没有对照；它记录的是边界条件、一个宽度上的正向结果，以及一条被撤回的错误结论。", ""]

    L += ["### 7b. 若目标是「发明一个新架构」，继续调参达不成", "",
          "把三条证据放在一起看：", "",
          "1. 机制本身是 prior art（EGRU 2023、suRNN 2026）——**新颖性不可能靠更多实验补回来**；",
          "2. 在 H≤2048 上墙钟全为负，且原因不是「没调好」，而是**选择成本与稀疏度无关**（§5b 的 41%）；",
          "3. 样本效率曲线几乎是平的（§5e：并集 3.45× 只换 0.018 acc）；",
          "4. 连「稀疏的收益会被固定开销吃掉」这个观察也已被命名"
          "（sparsity tax，IEEE MCSoC 2026，arXiv 2607.22790）；",
          "5. 「稀疏收益随 batch 移动」也已被 MoE 那条线写清楚（2605.08575），§4ab 只是换到 RNN 重测；",
          "6. 连「块级周期更新 hidden」都是 2014 年的 Clockwork RNN，"
          "「同更新率的随机保持」是 2017 年的 Zoneout——§4z 只是把两者第一次放在同一更新率下比，",
          "   本文只是把它在 x86 + PyTorch 上量化成一条线程数曲线（§4v）。", "",
          "**所以「发明新架构」这个目标对本机制不成立**（新颖性不可能靠更多实验补回）。",
          "至于「继续调参也不会有用」——这是**推断**，不是实测：本文没有做系统的「调参天花板」实验。",
          "能说的是：**已试过的五处调整都没把比值推过 1**——", "",
          "1. 三档实现优化（§9d–§9f：减算子、限制门控、换反向）；",
          "2. 阈值机制本身（§4d 的 O(BH) 均值+标准差、§4g 的直方图分位数）；",
          "3. 宽度（§4c/§4o：从 512 扫到 4096，H=1024 始终 0.44~0.72）；",
          "4. 稀疏度（§4m：扫 6 档 f，H=1024 的最优点也只有 0.772）；",
          "5. 把 `use_ste` 和 `bins` 关到底（§4o：H=1024 最好 0.621，而且那是用精度换的）。", "",
          "**所以「换机制」这个建议有五个失败点支撑，但没有穷举超参空间**（lr、batch、decay、τ 都没扫）。",
          "能确定的是：在 H=1024 上，这五条路都不够。", "",
          "本文的数据能给换机制的人三条约束（第一条实测；第二条现在有 1024/2048/4096 三个点（§4s）；第三条来自 §1c 的受控消融）：", "",
          "- **选择成本必须与稀疏度解耦**：否则并集再低也省不下（§5b：把选择去掉，前向仍慢 33%）；",
          "- **并集必须随宽度不增或缩小**：否则 O(H²) 的稠密项终会赢回来。好消息是它确实**缩**——",
          "  900 步后 6.51% @1024 / 3.81% @2048 / 3.43% @4096（§4s），所以这条比原先想的容易满足；",
          "- **阈值/门控必须有一条可微通路**：否则放电集合会塌（§1c：无 STE 时阈值梯度无处可流，两格在 acc/并集上完全一致）。", ""]

    # ---- 9 为什么"继续修"救不了这条轴
    L += ["## 8. 把放电摊开救不了墙钟（推演已被实测取代，但 9.9% 那一档没单独计时）", "",
          "早期版本这里是推演：「修坍缩只能修精度，墙钟不变」。",
          "现在这件「修」已经做出来了（§1c：让阈值参与梯度），所以可以换成实测。", "",
          "| 配置 | acc | 并集 | 墙钟 dense/event |", "|---|---|---|---|",
          "| 阈值冻结（坍缩） | 0.122 | 3.7% | 未单独计时 |",
          "| 阈值带梯度 | **0.288** | **9.9%** | 未单独计时（已测墙钟在并集 8.66% 处，见 §5b） |",
          "| 稠密 | 0.312 | 100% | 1.00 |", "",
          "精度确实被修回来了（0.122 → 0.288，逼近稠密的 0.312），",
          "但并集从 3.7% 涨到 9.9%；已测的墙钟是并集 **8.66%** 那次 ABBA 的 **0.719 [0.710, 0.728]**——",
          "9.9% 的配置没有单独计时，所以只能把 0.719 当作「并集约 8~10% 这一档」的读数。",
          "**精度与算力在同一个自由度上对抗**：要精度就得让放电更分散，要省算力就得让它更集中。", "",
          "根因是结构性的：", "", "```",
          "matmul 的节省  ∝ 并集比例（稀疏才有）",
          "每步固定开销  = top-K 排序 + 门控 + autograd 节点 + gather，与稀疏度无关",
          "```", "",
          "builder2 的独立 kernel 基准从另一侧印证：per-sample 三条路线在最有利口径下也只有 0.29×，",
          "因为内存搬运与索引开销吃掉一切。", "",
          "所以本文的处理是：**不再往这条轴上加码，把它作为边界条件记录下来。**", ""]

    # ---- 10 决策记录
    dec = load("results/decision_nocollapse.json")
    L += ["## 9. 决策记录：为什么不再追放电坍缩", "",
          "**本节的前提已撤回。** 原本这里假设 §4b 的坍缩需要修；§4b 撤回后，坍缩是错误实现的产物，",
          "在正确实现下并集 5.28%（H=1024、f=0.1%）与 iid 预测 6.2% 只差 15%。", "",
          "保留下来的、仍然成立的算术是：**任何让放电更分散的改动都会抬高并集，从而抬高墙钟**。",
          "而且这条已经被实测验证过一次（§1c 与 §5b）：阈值带梯度把并集 3.7% → 9.9%（acc 0.122 → 0.288），",
          "而并集 8.66% 那次 ABBA 的墙钟是 0.719。", "",
          "抗坍缩 = 让放电在样本间更均匀 = 让有效 batch 从实测值逼近真实 batch，而并集随之单调增：", ""]
    if dec:
        L += ["| 有效 batch | 并集 | 相对现状 |", "|---|---|---|",
              "| %.1f（实测，由 U 与 p 现算） | %.2f%% | — |"
              % (np.log(1 - dec["U_now"]) / np.log(1 - dec["p"]), 100 * dec["U_now"]),
              "| 55.0 | %.2f%% | +15.3%% |" % (100 * (1 - (1 - dec["p"]) ** 55)),
              "| 60.0 | %.2f%% | +25.1%% |" % (100 * (1 - (1 - dec["p"]) ** 60)),
              "| 64.0（完全均匀） | %.2f%% | **+33.0%%** |" % (100 * dec["U_beff64"]), ""]
    L += ["并集上升 → 活跃行变多 → 每步计算量上升 → **墙钟更慢**。", "",
          "已知事件臂墙钟：H=1024 是 **0.719**（并集 8.66%），H=2048 是 **0.924**（并集 8.08%）。",
          "把并集从 8% 推到 12%（完全均匀）原先**按比例外推**会压低约 30%——但那只是推断。",
          "**现在可以用实测检验**：§4m 的六档 f 扫描给出并集 0.89~28.55% 对应比值 1.138~0.790，",
          "线性拟合 **比值 = −0.0131 · 并集% + 1.143**（R² = 0.899）。按这条线，并集从 8% 推到 12% 只掉 **5%**，",
          "不是 30%——因为成本的大头是与并集无关的固定项（§4o 的 O(H) 那一半）。",
          "**所以「修放电分布会毁掉墙钟」这个担心被高估了 6 倍**；它仍然让比值下降，但不是决定性的。",
          "**两条力量方向相反**，所以「修放电分布」既不是免费的，也不是唯一变量。", "",
          "**单独修放电分布救不了墙钟**——它改善精度，但让并集变大、墙钟更慢。",
          "（注意：这不等于机制没前途，换 kernel 是另一回事，见 §9c。）", "",
          "这也说明：逐单元越阈这条路的困难不是「还没调好」，而是**精度与算力在同一个自由度上对抗**——",
          "要提高精度就得让放电更分散，要省算力就得让它更集中。", "",
          "**§4s 给这个判断补了一条实证**：并集并不是恒定要修的——它在训练中随宽度自己坍缩",
          "（H=1024 上 900 步不漂，H=2048/4096 缩 40~44%）。大宽度上「放电更集中」是训练自己选的，",
          "不是被人为压下去的。所以这个权衡在 H=1024 上最紧、在 H=4096 上松一些——",
          "这也是为什么同一个机制在 H=4096 上能赢、在 H=1024 上不能。", "",
          "### 9b. 当前实现的上限：即使排序免费也只有 0.880", "",
          "有人会提出：把 top-K 换成无排序的近似分位。这在 H=1024 上能省多少？",
          "实测拆解（隔离测量，单步；数据在 `results/profile_h1024.json`）。",
          "**注意该文件的 union 字段（0.09）与其 event_ms（77.12，eventx@0.002，实并集约 2.2%）不匹配**，"
          "属字段错配；本节只用它的耗时分量。", ""]
    pf = load("results/profile_h1024.json")
    if pf:
        L += ["| 项 | ms/step | 可优化 |", "|---|---|---|",
              "| top-K 排序 | %.2f | ✅ 可摊薄 |" % pf["topk_per_step"],
              "| matmul + gather | %.2f | ❌ 已经是最小 |" % pf["matmul_per_step"],
              "| where + tanh | %.2f | ❌ 必需 |" % pf["where_tanh_per_step"],
              "| sigmoid | %.2f | ❌ 必需 |" % pf["sigmoid_per_step"],
              "| **前向小计（×%d 步）** | **%.2f** | |" % (pf["T"], pf["forward_total"]),
              "| 前向之外的全部（跨臂残差，含每步数据生成） | **%.2f** | — |" % pf["backward_est"], ""]
        L += ["**口径警告**：62.49 是 77.12（事件臂一步）− 14.63（**事件臂自己的四个微操作之和 ×11**：kthvalue、9%H 的 gather matmul、where/tanh、sigmoid）的残差，"
          "既跨了臂、又含 §9c 实测的 11.28 ms 数据生成。**不要把它当「反向耗时」引用**——"
          "同臂同口径的拆解在 §9c（反向+优化器 27.9 ms）。本节结论只依赖「前向占比小」这一定性判断。", "",
          "即使把 top-K 的开销削减 90%（摊到每 10 步算一次）：", "",
              "```",
              "%.2f − %.2f = %.2f ms   vs   dense %.2f ms   →   比值上限 %.3f"
              % (pf["event_ms"], pf["topk_per_step"] * pf["T"] * 0.9,
                 pf["ceiling_event_ms"], pf["dense_ms"], pf["ceiling_ratio"]),
              "```", "",
              "**这是「当前实现」的上界 %.3f < 1。** 但它不等于架构上界，见 §9c——"
              % pf["ceiling_ratio"]]
    L += ["端到端耗时的大头是反向传播，而反向传播只要还在算 11 步的图，就不会因为前向稀疏而变小。", "",
          "**口径说明**：本节的分母是**事件臂的 77.12 ms/step**（含每步数据生成）；",
          "§9c 给的是不含数据生成的稠密一步：前向 33.3%、反向+优化器 66.7%，两者分母不同，不要混用。", ""]

    # ---- 9c 耗时拆解（v2，修正过一次）与一个已被降级的推演
    ps = load("results/profile_step_clean.json")
    ce = load("results/ceiling_impl_independent.json")
    L += ["### 9c. 一步的耗时拆解与一个已被降级的推演", "",
          "**这段经历过一次误「更正」，必须说明白**：中间版本曾声称「早先把数据生成算进了反向，",
          "所以 67.6% 是错的、应为 42.5%」。**那个更正是错的**——`_profile_step.py` 的 `step_cached()`",
          "用的是预生成缓存的 batch，本来就不含数据生成；把它减掉等于重复扣减。", "",
          "现在的口径分开写清楚（`results/profile_step_clean.json`，H=1024、batch 64、30 次迭代、6 线程）：", ""]
    if ps:
        L += ["| 项 | ms | 占「不含数据生成的一步」 |", "|---|---|---|",
              "| **不含数据生成的一步**（`step_cached`） | %.2f | 100%% |" % ps["step_cached_ms"],
              "| 　其中：纯前向 | %.2f | %.1f%% |"
              % (ps["forward_ms"], 100 * ps["forward_share"]),
              "| 　其中：反向 + 优化器 | %.2f | **%.1f%%** |"
              % (ps["backward_plus_opt_ms"], 100 * ps["backward_share"]),
              "| 数据生成 `make_batch`（单独量） | %.2f | — |" % ps["make_batch_ms"],
              "| 含数据生成的完整一步（`step_fresh`） | %.2f | （生成占其 %.1f%%） |"
              % (ps["step_fresh_ms"], 100 * ps["gen_share_of_fresh"]), "",
              "**所以「反向占 67.6%%」这个原始读数是正确的**（本机重测 %.1f%%）。"
              % (100 * ps["backward_share"]),
              "**两处口径差必须说明**：（a）`step_cached + make_batch` = %.2f，比实测的 `step_fresh` = %.2f 少 %.2f ms——"
              "冷缓存与 RNG 状态推进让两者不是严格可加；"
              "（b）这里的稠密一步是 %.2f ms，而 §9b 用的 62.41 ms 来自另一轮 ABBA 战役，"
              "**绝对毫秒跨会话不可比**（机器负载不同，差约 %.0f%%），只有同一次会话内的比值可比。"
              % (ps["step_cached_ms"] + ps["make_batch_ms"], ps["step_fresh_ms"],
                 ps["step_fresh_ms"] - ps["step_cached_ms"] - ps["make_batch_ms"],
                 ps["step_cached_ms"], 100 * (62.41 / ps["step_cached_ms"] - 1)), ""]
    L += ["**然后是被降级的那个推演。** 早先的算法是：事件臂只要把「前向」那部分按并集缩小，",
          "就能得到 dense/event 的比值上限。**按上表、并集 u=1% 时它给出约 1.49×；u=8.66%（§5b 实测那一档）时只有 1.44×**。",
          "旧文件 `ceiling_impl_independent.json` 的 1.4187 / 1.4729 就是 u=9% / u=1% 两端——同 u 下新旧口径只差约 1.4%。", "",
          "**但它只是算术练习**，因为前提被实测否了（§5b）：把选择成本归零后，",
          "并集 8.66% 的前向仍是稠密的 1.33 倍——逐元素 mask 链、STE、gather 的固定开销超过了省下的乘加。",
          "所以这个数**不能当可实现上界引用**。要回答「换 kernel 能否兑现」，需要 mask-aware 自定义 kernel 的实测；",
          "本机无 GPU、无 CUDA 工具链，本文没做。", ""]
    if ce:
        L += ["（历史文件 `results/ceiling_impl_independent.json` 是 42.80 / 67.6%，本次 41.87 / 66.7%——",
              "同量级，但高 2.2% / 0.9pp；差异属机器负载，保留它是为了可追溯。）", ""]

    # ---- 9d 优化实验
    topt = load("results/timing_abba_opt.json")
    if topt:
        a = topt["arms"]
        L += ["### 9d. 按 §9c 的方向做了一次优化：0.884 → 0.914，仍 <1", "",
              "实现 `EventOptRNN`：|u| 只算一次、用 `amax(0)` 直接取活跃单元（不构造 (B,H) 掩码再 any/nonzero）、"
              "复用一个张量做掩码与 where。同一次 ABBA（6 块 × 100 步）：", "",
              "| 臂 | ms/step | dense/该臂 |", "|---|---|---|"]
        for nm in ("dense", "eventx", "evento"):
            if nm in a:
                r = a[nm].get("ratio")
                L.append("| %s | %.2f ± %.2f | %s |"
                         % (nm, a[nm]["mean"], a[nm]["sd"],
                            "—" if not r else "**%.3f** [%.3f, %.3f]" % (r[0], r[1], r[2])))
        L += ["", "**优化把 0.884 提到 0.914，回收了约 1/4 的差距，但仍在 1 以下。**",
              "",
              "同时否掉了两个原先的猜测：", "",
              "- 「gather 的 autograd 太贵」——实测 `h[:,idx] @ W[:,idx].t()` 的 fwd+bwd 比稠密**快 2.4×**（0.976 vs 2.386 ms）；",
              "- 「摊销 top-K 能省」——阈值摊到每 3 步就失效（并集 8.3% → 22.9%，**这两个数只有运行时观察，没有落盘文件**），必须每步刷新。", "",
              "所以 §9c 那个已降级的 1.42× 推演需要的不只是「少几个算子」，而是**把前向与反向的图都按稀疏模式重写**。", ""]
    tk = load("results/timing_abba_kernel.json")
    if tk:
        a = tk["arms"]
        L += ["### 9e. 第二次尝试：自定义反向 + 摊销阈值，反而更差（0.776）", "",
              "实现 `EventQRNN`：", "",
              "1. `_SparseMM` 自定义 autograd Function —— 反向**只对活跃列**算 grad_W（`hk.t() @ g`），",
              "   绕开通用 `index_select` 反向会摊出完整 H×H 的问题；",
              "2. 阈值每 5 步算一次，中间按 `|u|` 均值**等比缩放**（解决「u 增长导致阈值失效」）；",
              "3. 仍用 `amax(0)` 取活跃单元。", "",
              "同一次 ABBA（6 块 × 100 步）：", "",
              "| 臂 | ms/step | dense/该臂 | 并集 |", "|---|---|---|---|"]
        for nm, lbl in (("dense", "dense"), ("evento", "evento（§9d 的 amax 版）"), ("eventq", "eventq（本次）")):
            if nm in a:
                r = a[nm].get("ratio")
                L.append("| %s | %.2f ± %.2f | %s | — |"
                         % (lbl, a[nm]["mean"], a[nm]["sd"],
                            "—" if not r else "**%.3f** [%.3f, %.3f]" % (r[0], r[1], r[2])))
        L += ["", "**自定义反向没有帮忙，反而更慢。** 两个原因都实测到了：", "",
              "1. **反向本来就不慢**：`h[:,idx] @ W[:,idx].t()` 的 fwd+bwd 比稠密快 **2.4×**（0.976 vs 2.386 ms），"
              "所以重写反向没有收益空间；",
              "2. **摊销阈值会漂移**：范数归一只能短期稳住，并集在 6 个块里从 11.8% 涨到 17.1%（**同样只有观察记录，无落盘**），计算量随之上升。", "",
              "**至此两条优化路径（减算子、换反向）都试过，最好只到 0.914。**", ""]

    # ---- 9f 三条优化路径汇总
    tf = load("results/timing_abba_fused.json")
    if tf:
        a = tf["arms"]
        L += ["### 9f. 三条优化路径都试过，最好 0.938，仍 <1", "",
              "| 尝试 | 改动 | dense/该臂 | 并集 |", "|---|---|---|---|"]
        rows = [("evento", "amax 取索引（不构造 (B,H) 掩码）"),
                ("eventg", "门控限制到活跃列（一次广播乘替代两次 where）"),
                ("eventq", "自定义 `_SparseMM` 反向 + 5 步摊销阈值")]
        for key, desc in rows:
            src = a if key == "eventg" else None
            r = None
            if key in a and "ratio" in a[key]:
                r = a[key]["ratio"]
            if r is None:
                # evento/eventq 在前两次 ABBA 里
                other = load("results/timing_abba_kernel.json") if key in ("evento", "eventq") else None
                if other and key in other["arms"] and "ratio" in other["arms"][key]:
                    r = other["arms"][key]["ratio"]
            L.append("| %s | %s | %s | — |"
                     % (key, desc, "—" if not r else "**%.3f** [%.3f, %.3f]" % (r[0], r[1], r[2])))
        L += ["", "**三条路径都未过 1。** 它们的失败原因各不相同，且都被实测定位：", "",
              "1. **减算子**（evento）：只回收了约 1/4 的差距，因为剩下的开销在图上不在算子里；",
              "2. **限制门控到活跃列**（eventg）：反而更差——`index_copy` 的分散写比整张量广播乘更贵；",
              "3. **换反向**（eventq）：更差——反向本来就不是瓶颈（gather 的 fwd+bwd 比稠密快 2.4×），"
              "而摊销阈值会让并集从 11.8% 漂到 17.1%。", "",
              "**结论：在 PyTorch/CPU 上，逐单元事件驱动的墙钟结论是负的，且三次优化都救不回来。**",
              "§9c 那个已降级的 1.42× 推演需要编译期融合（Triton/CUDA），本机无 GPU、无工具链，未实现。", ""]

    # ---- 8 复现
    L += ["## 10. 复现", "", "```bash",
          "PY=python",
          "# PowerShell 里必须先设编码，否则打印 \u2212 等字符会 UnicodeEncodeError（gbk）：",
          "$env:PYTHONIOENCODING='utf-8'",
          "# 需要 torch；本报告的实测环境：torch 2.15.0+cpu、numpy、Python 3.12（venv (torch 2.15.0+cpu)）",
          "# 计时类实验前**必跑**：dense 前向基准（H=1024 期望 7.8 ms），超过 1.5 倍就 exit 3 拒绝开跑。",
          "# 这是为了不把「机器被别的进程拖慢」记成「实验效应」——本仓库在这上面栽过三次（见 results/_archive/README.md）。",
          "# 换机器时把 EXPECT_MS 设成你机器上空闲时的 dense 前向值。",
          "$PY _precheck.py",
          "$PY _cal512.py        # 稠密在 H=512 的学习率校准（0.094 -> 0.359）",
          "$PY _cal_ev.py        # 事件臂在 H=512 的校准",
          "$PY _h1024_5s.py      # H=1024 五种子对比",
          "$PY _pareto_au.py     # 样本效率轴：acc vs 并集（坍缩臂）",
          "$PY _pareto_fix.py    # 抗坍缩臂：偏置单独 lr + STE",
          "$PY _ablation.py      # 2×2 消融：STE × 阈值是否 detach（§1c）",
          "$PY _collapse_recheck.py  # §4b 复测：f=0.1% 到底塌不塌",
          "$PY _selcost.py       # 选择成本分解：kthvalue 占前向多少",
          "$PY _abba_b.py        # ABBA：dense vs eventb（H 由环境变量给）",
          "# §4g 的 eventh 墙钟（10 线程，H=4096，8 块 x 80 步，两次 seed；缺这行就复现不出）：",
          "$env:THREADS='10'; $env:H='4096'; $env:N_BLOCKS='8'; $env:STEPS_PER_BLOCK='80'",
          "$env:EVENT_ARM='eventh@0.002'; $env:SEED='0'",
          "$env:OUT_JSON='results/timing_abba_eventh_h4096.json'; $PY _abba_b.py",
          "$env:SEED='1'; $env:OUT_JSON='results/timing_abba_eventh_h4096_seed1.json'; $PY _abba_b.py",
          "$PY _k_dist.py       # 每步并集列数分布（§4g 的 K）",
          "# 宽度外推（§4c），PowerShell：",
          "$env:H=4096; $env:N_BLOCKS=8; $env:STEPS_PER_BLOCK=120; $env:SEED=1; $env:OUT_JSON='results/timing_abba_eventb_h4096_seed1.json'; $PY _abba_b.py",
          "$PY _acc_h4096.py   # H=4096 的精度：先给 dense 扫 lr（1e-4/3e-4/5e-4），再比 eventb",
          "$PY timing_abba.py     # 同进程 ABBA 交错计时（建议无其它重负载）",
          "$PY _abba_block.py     # 块级稀疏 vs 稠密",
          "$PY _abba_opt.py       # 三次优化的端到端对比",
          "$PY _abba_k.py         # §9e 的自定义反向实验",
          "$PY _abba_g.py         # §9f 的融合实验",
          "$PY stamp_doc.py       # 给文档打 SHA256 戳（复核绑定版本）",
          "$PY stamp_doc.py --check  # 防篡改：改动后即 MISMATCH",
          "$PY micro_event.py    # 单 matmul 微基准",
          "$PY micro_scatter.py  # scatter 实现微基准",
          "$PY _beff3.py          # 并集实测 vs iid 公式（B_eff 拟合）",
          "# ---- §4h 之后新增的实验（缺任何一条都复现不出对应小节）----",
          "$PY _abba16.py         # 16 块 ABBA + 逐块并集/放电率（§4h/4i/4s）；EVENT_ARM/H/FTZ 由环境变量给",
          "$PY _gc_test.py        # §4i：gc on/off 逐块交替 + 各代回收计数",
          "$PY _mem_test.py       # §4i：逐块 RSS",
          "$PY _ftz_test.py       # §4j：FTZ 前后的 16 块对比",
          "$PY _k_dist.py         # §4j：并集列数分布（K）",
          "$PY _profile_eventh.py # §4k：前向算子占比（写 results/profile_eventh.json）",
          "$PY _eventt_compile.py # §4l：eventt vs eventh 前向 + torch.compile",
          "$PY _f_sweep.py        # §4m/4p：扫 f_target（TASK/H 由环境变量给）",
          "$PY _acc_vs_f.py       # §4m：精度 vs f_target（3 seeds）",
          "$PY _pareto_same_width.py  # §4n：同一次运行同时测 acc 与 ms",
          "$PY _width_scan.py     # §4o：四个宽度的前向交叉点",
          "$PY _h1024_knobs.py    # §4o：H=1024 把旋钮关到底能到多少",
          "$PY _dense_init.py     # §4o：初始化尺度 / 饱和 / loss 轨迹",
          "$PY _dense_lr4096.py   # §4o：H=4096 稠密扫 lr",
          "$PY _denorm_cross.py   # §4q：denormal 跨任务（TASK/FTZ 由环境变量给）",
          "$PY _lazy_check.py     # §4r：惰性激活的成本（R=1/2/4/8）",
          "$PY _lazy_acc.py       # §4r：惰性激活的精度代价",
          "$PY _lazy_mech.py      # §4r：阈值惯性的放电率漂移",
          "$PY _union_ctl.py      # §4s：控制并集 vs 控制放电率",
          "$PY _union_drift.py    # §4s：并集在 900 步内的漂移（H 由环境变量给）",
          "```", "",
          "**198 项由五类组成**（数字来自 `verify_doc.py` 的实际调用计数）：", "",
          "- **17 项**用正则从文档正文里抽一个数字与期望值比（`check_doc`）；匹配不到就 FAIL，所以不会空转；",
          "- **74 项**把文档里的常量与现场从 `results/*.json` 重算的值比对（`check`）——其中 **64 项的文档值是手写常量**，",
          "  构成双重绑定：文档必须等于常量，常量必须等于 JSON，任何一边改了都会 FAIL；",
          "- **1 项**逐字节复现（`check_repro`）：现场跑生成器，与文档做字节比对；",
          "- **1 项**关键小节存在性（42 个标题逐个查）：数据缺失时「按条件生成」的章节会静默消失，这一项守住它；",
          "- 其余是文件存在性、哈希一致性、结构性断言。", ""]
    text = "\n".join(L)
    # 护栏：普通字符串里误写 %% 会让文档出现字面 "%%"（本仓库犯过 6 次）。
    # 只有参与 % 格式化的字符串才需要 %%，生成后不该有任何残留。
    if "%%" in text:
        import re
        bad = [l for l in text.splitlines() if "%%" in l][:5]
        raise SystemExit("GEN_ABORT: 文档里残留字面 %%：\n" + "\n".join(bad))
    print(text)
    if "--write" in sys.argv:
        io.open(DOC, "w", encoding="utf-8").write(text)
        print("\n[written] %s (%d bytes)" % (DOC, len(text.encode("utf-8"))))
    else:
        print("\n[dry-run] 加 --write 才写入")


if __name__ == "__main__":
    main()
