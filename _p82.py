import io
p = "gen_results.py"
s = io.open(p, encoding="utf-8").read()

# ---------- 1) 撤回 §1b 的错误说法 ----------
i = s.find("    # ---- 1b STE 是必需的")
j = s.find("    # ---- 2 ")
assert 0 <= i < j
new1b = '''    # ---- 1b 勘误：撤回「STE 是必要条件」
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
          "二者的干净 2×2 消融尚未完成，本文不在此下结论。", ""]

'''
s = s[:i] + new1b + s[j:]

# ---------- 2) 重写 5d：这是机制对比，不是等价性检验 ----------
a = s.find('    fa = load("results/final_acc_union.json")')
b = s.find('    L += ["### 5a.')
assert 0 <= a < b
new5d = '''    fa = load("results/final_acc_union.json")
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
        L += ["### 5d. 同一训练脚本下的四格对照", "",
              "为排除「不同脚本」这个混杂，下面所有臂用**完全相同**的训练代码",
              "（同数据顺序、同 lr=5e-4、同 `clip_grad_norm_(1.0)`、同 seeds 0/1/2）：", "",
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
                  "冻结后两者无实质差别，所以**逐神经元可学阈值偏置不是并集从 2.2%% 涨到 9.6%% 的原因**。",
                  "§5a 里「自适应阈值能分配放电」的猜测据此撤回。", ""]
        if cx and cb0:
            dense = load("results/timing_abba.json")
            L += ["**这条对照的正向读数**：`eventb` 用 %.1f%% 的并集拿到 acc %.3f，"
                  % (100 * cb0[1], cb0[0]),
                  "而坍缩的 `eventx` 只用 %.1f%% 并集却只有 acc %.3f。" % (100 * cx[1], cx[0]),
                  "坍缩不是省算力，是**把容量浪费掉**：省下的行数换不来精度。", ""]

'''
s = s[:a] + new5d + s[b:]

io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("1b retracted, 5d rewritten")
