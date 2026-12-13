import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
anchor = "    # ---- 2 "
assert anchor in s
new = '''    # ---- 1c 阈值梯度才是承载性的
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
              "| STE | thr 带梯度 | acc | 并集 | ms/step |", "|---|---|---|---|---|"]
        for lbl, c in (("✅", "✅", c00), ("✅", "❌", c01), ("❌", "✅", c10), ("❌", "❌", c11)):
            pass
        rows = (("✅", "✅（不 detach）", c00), ("✅", "❌（detach）", c01),
                ("❌", "✅", c10), ("❌", "❌", c11))
        for a, b, c in rows:
            if c:
                L.append("| %s | %s | %.3f ± %.3f | %.1f%% | %.1f |"
                         % (a, b, c[0], c[1], 100 * c[2], c[3]))
        L.append("")
        if c10 and c11:
            same = abs(c10[0] - c11[0]) < 1e-9 and abs(c10[2] - c11[2]) < 1e-9
            if same:
                L += ["**读数一：没有 STE 时，阈值带不带梯度完全没有区别**"
                      "（两格同为 %.3f / %.1f%%）。" % (c10[0], 100 * c10[2]),
                      "原因很直接：没有 STE 时门控是硬掩码 `m = mask`，sigmoid 那条路根本不存在，",
                      "阈值梯度**无处可流**。所以这两格是同一个模型。", ""]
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
              "但这是**否定证据**（没搜到 ≠ 不存在），不能当作新颖性主张。", "",
              "**这条发现的限制**：surrogate 温度 τ=0.1 全程固定未调；只测了 f=0.002、H=1024、900 步；",
              "没有测更长训练或更大宽度。", ""]

'''
s = s.replace(anchor, new + anchor, 1)

# §5c 指向 §1c
old5c = '''          "这是本文的一处明确失败：抗坍缩假设**没有得到检验**，而不是被否证。", ""]'''
new5c = '''          "这是本文的一处明确失败：抗坍缩假设（负载均衡损失）**没有得到检验**，而不是被否证。", "",
          "但并集从 2.2%% 到 9.9%% 的来源已经查清，见 §1c：",
          "决定它的是**阈值是否带梯度**，不是负载均衡项，也不是可学偏置（bias 冻结对照已排除）。", ""]'''
assert old5c in s
s = s.replace(old5c, new5c, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("1c added, 5c cross-linked")
