import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()

# 1) §2 首表：删掉硬编码，改为从 union_measured.json 生成
i = s.find('    L += ["## 2. 并集才是真实计算量"')
j = s.find('    bf = load("results/beff_fit.json")')
assert 0 <= i < j
new = '''    L += ["## 2. 并集才是真实计算量", "",
          "按单元 gather 时，一次前向要算的是**整个 batch 的并集**，不是每样本的活跃集。",
          "下面的数全部来自 `results/union_measured.json`（11 个配置实跑，非公式）。", ""]
    um = load("results/union_measured.json")
    if um:
        ex = [r for r in um if r["kind"] == "eventx"]
        L += ["精确 top-K（放电率可控）的实测：", "",
              "| 每对放电率 p | 实测并集 |", "|---|---|"]
        for r in ex:
            L.append("| %.3f%% | %.2f%% |" % (100 * r["pair"], 100 * r["union"]))
        L.append("")
        ctl = [r for r in um if r["kind"] == "eventf"]
        if ctl:
            L += ["阈值控制器版：%d 个配置的实测放电率落在 %.2f%%~%.2f%%，与目标无关（饱和）："
                  % (len(ctl), 100 * min(r["pair"] for r in ctl), 100 * max(r["pair"] for r in ctl)), "",
                  "| 目标 f | 实测 p | 实测并集 |", "|---|---|---|"]
            for r in ctl:
                L.append("| %.1f%% | %.2f%% | %.1f%% |"
                         % (100 * r["f_target"], 100 * r["pair"], 100 * r["union"]))
            L.append("")
'''
s = s[:i] + new + s[j:]

# 2) 口径修正
s = s.replace('"| v2 精确 top-K | 只完成 1/15 |', '"| v2 精确 top-K | 只完成 2/15 |')
s = s.replace("**控制器饱和**：11 个配置实测放电率全部收敛到约 2%，与目标无关",
              "**控制器饱和**：4 个配置实测放电率全部落在 1.96%~2.28%，与目标无关")
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§2 first table now measured; wording fixed; compiles")
