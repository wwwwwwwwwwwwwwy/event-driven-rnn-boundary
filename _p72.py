import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
old = '''    L += ["### 5b. 两条已定位的失败模式", "",'''
new = '''    lm = load("results/balance_lambda.json")
    if lm:
        L += ["### 5c. λ 扫描：抗坍缩的失败主要不是均衡损失造成的", "",
              "| λ（均衡损失权重） | acc | 并集 |", "|---|---|---|"]
        for lam in (1.0, 0.1, 0.01):
            rs = [r for r in lm if r["lam"] == lam]
            if rs:
                L.append("| %g | %.3f | %.1f%% |"
                         % (lam, np.mean([r["acc"] for r in rs]),
                            100 * np.mean([r["union"] for r in rs])))
        L += ["| 无偏置对照（eventx） | 0.160 | 2.2% |", "",
              "**即使把均衡损失几乎关掉（λ=0.01），acc 仍只有 0.043。** 所以差异不来自负载均衡，",
              "而来自**可学习阈值偏置本身**：", "",
              "Adam 的步长与梯度大小无关，每步都走约 `lr=5e-4`；900 步下来 `bias` 漂移约 **0.45**，",
              "而 `|u|` 的尺度也在 0.5 量级——**阈值被优化器推乱了**。", "",
              "所以本节实验**没有干净地检验「负载均衡能否解决坍缩」**：偏置需要单独的小学习率"
              "（或不用 Adam）才能公平检验。这是我们实现的缺陷，如实记录。", ""]

    L += ["### 5b. 两条已定位的失败模式", "",'''
assert old in s
s = s.replace(old, new, 1)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("5c added with the optimizer-interaction caveat")
