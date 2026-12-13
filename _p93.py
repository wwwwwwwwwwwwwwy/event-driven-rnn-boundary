import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()

renames = [("### 5d. 同一训练脚本下的四格对照", "### 5a. 同一训练脚本下的四格对照"),
           ("### 5e. 墙钟：并集 8.66% 仍然比稠密慢 1.39 倍",
            "### 5b. 墙钟：并集 8.66% 仍然比稠密慢 1.39 倍"),
           ("### 5a. 抗坍缩（负载均衡）的比较：未能干净归因",
            "### 5c. 抗坍缩（负载均衡）的比较：未能干净归因")]
for a, b in renames:
    assert a in s, a
    s = s.replace(a, b, 1)

# 恢复被 §5 重写时覆盖掉的 λ 扫描一节（编号 5d，放在 §6 之前）
anchor6 = "    # ---- 6 参数"
assert anchor6 in s
lam_block = '''    # ---- 5d λ 扫描（恢复：早先重写 §5 时被覆盖）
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
              "**本文因此不把「负载均衡无效」当作结论**——它从未在正确实现上被检验。", ""]

'''
s = s.replace(anchor6, lam_block + anchor6, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("renumbered 5a/5b/5c, lambda section restored as 5d")
