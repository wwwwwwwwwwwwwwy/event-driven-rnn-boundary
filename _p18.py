import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
old = '''    L += ["", "**iid 公式高估**：f=5%% 时实测 78.3%% 而公式给 96.3%%，隐含有效 batch ≈30 而非 64。",
          "所以本文的并集一律用**实测值**，不用公式。", ""]'''
new = '''    bf = load("results/beff_fit.json")
    L += [""]
    if bf:
        L += ["**iid 公式系统性高估。** 反解「有效 batch」B_eff = ln(1-U)/ln(1-f)：", "",
              "| f | 实测并集 | iid 公式(B=64) | 反解 B_eff |", "|---|---|---|---|"]
        for r in bf["rows"]:
            L.append("| %.1f%% | %.1f%% | %.1f%% | %.1f |"
                     % (100 * r["f"], 100 * r["U"], 100 * r["iid"], r["b_eff"]))
        ft = bf["fit"]
        L += ["",
              "拟合：**B_eff = %.2f %+.2f · log10(f)**，R² = %.3f。" % (ft["a"], ft["b"], ft["r2"]),
              "",
              "也就是说 f 从 0.1%% 增到 5%%，有效 batch 从 %.1f 掉到 %.1f——"
              "**放电在样本间高度相关，少数神经元被反复选中**，所以并集增长比 iid 预测慢。"
              % (bf["rows"][0]["b_eff"], bf["rows"][-1]["b_eff"]),
              "",
              "本文的并集一律用**实测值**；报告 f 与并集时必须同时给 B，因为 B_eff 依赖 B 与相关性结构。", ""]
    else:
        L += ["（B_eff 拟合文件缺失，先跑 _beff2.py）", ""]'''
assert old in s
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)
print("gen_results now includes B_eff fit")
