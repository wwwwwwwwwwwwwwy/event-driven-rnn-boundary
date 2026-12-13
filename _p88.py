import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()

# ---------- 1) 插入 5e ----------
anchor = '    L += ["### 5a.'
assert anchor in s
new5e = '''    # ---- 5e 墙钟：8.66% 并集仍慢
    tb = load("results/timing_abba_eventb.json")
    sc = load("results/selection_cost.json")
    if tb:
        L += ["### 5e. 墙钟：并集 8.66%% 仍然比稠密慢 1.39 倍", "",
              "同进程 ABBA，8 块 × 120 步，H=1024，batch=64：", "",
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
              "选择成本（对 64×1024 个膜电位做 kthvalue）= **%.2f ms，占完整前向的 %.0f%%**。"
              % (sc["eventb_full"] - sc["eventb_nosel"],
                 100 * (sc["eventb_full"] - sc["eventb_nosel"]) / sc["eventb_full"]),
              "",
              "**关键读数：即使把选择成本归零，并集 8.66%% 的传播仍比稠密慢 %.0f%%。**"
              % (100 * (sc["eventb_nosel"] / sc["dense"] - 1)),
              "省下的乘加，被逐元素 mask 链、STE 与 gather 的固定开销吃光。", ""]
    if tb:
        L += ["**因此稠密在两个轴上都占优**：稠密 acc 0.312 / 并集 100%% / 1.00×，",
              "事件臂 acc 0.280 / 并集 %.2f%% / %.3f×。" % (100 * tb["union_frac"], tb["ratio_mean"]),
              "稀疏没有换来精度，也没有换来时间。", ""]

'''
s = s.replace(anchor, new5e + anchor, 1)

# ---------- 2) 在 9c 末尾加实测修正 ----------
old9c_tail = '''              "本文没有做这件事（本机无 GPU、无 CUDA 工具链），所以只能说：**上限 1.42× 存在，但未被实现。**", ""]'''
new9c_tail = '''              "本文没有做这件事（本机无 GPU、无 CUDA 工具链），所以只能说：**上限 1.42× 存在，但未被实现。**", ""]
        sc9 = load("results/selection_cost.json")
        tb9 = load("results/timing_abba_eventb.json")
        if sc9 and tb9:
            L += ["**实测修正（后补）**：本节的推演有一个前提——前向开销随并集按比例缩小。",
                  "在并集 %.2f%% 处实测并不成立：" % (100 * tb9["union_frac"]), "",
                  "| 前向 | ms/step | 相对稠密 |", "|---|---|---|",
                  "| 稠密 | %.2f | 1.00 |" % sc9["dense"],
                  "| 事件臂（选择成本归零） | %.2f | %.2f |"
                  % (sc9["eventb_nosel"], sc9["eventb_nosel"] / sc9["dense"]),
                  "| 事件臂（完整） | %.2f | %.2f |"
                  % (sc9["eventb_full"], sc9["eventb_full"] / sc9["dense"]), "",
                  "去掉选择后前向仍是稠密的 %.2f 倍，端到端 %.3f。"
                  % (sc9["eventb_nosel"] / sc9["dense"], tb9["ratio_mean"]),
                  "**所以 1.42× 不能作为「可实现上界」引用，只能作为算术推演。**",
                  "本文据此把 §9c 的地位从「上限」下调为「假设性推演」。", ""]'''
assert old9c_tail in s
s = s.replace(old9c_tail, new9c_tail, 1)

io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("5e inserted, 9c corrected")
