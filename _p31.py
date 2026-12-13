import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace('''"1. 并集约 **25%%**，不属于高稀疏；",''', '''"1. 并集约 **25%**，不属于高稀疏；",''')
s = s.replace('''"2. 收益只有约 **9%%**，不是文献里常见的数倍；",''', '''"2. 收益只有约 **9%**，不是文献里常见的数倍；",''')
io.open(p,"w",encoding="utf-8").write(s)

# README 同步真实数字
r = io.open("README.md",encoding="utf-8").read()
r = r.replace("| block@8（并集 25%） | 见 §0b | 59.8 ± 1.0 | **1.088 [1.032, 1.153]** |",
              "| **block@8（并集 25%）** | **0.327**（n=8） | 61.02 ± 6.23 | **1.088 [1.032, 1.153]** |")
r = r.replace("| dense | 0.313 | 63.7 ± 0.4 | — |",
              "| dense | 0.312（n=8） | 66.13 ± 5.88 | — |")
r = r.replace("**快约 9%，精度见 `BRAINALG_RESULTS.md` §0b 的配对 CI。**",
              "**配对 Δacc（dense − block@8）= −0.0150，95% CI [−0.0286, −0.0005]，CI 不含 0。**\n\n"
              "**所以它不仅更快（9%），精度还显著更高 1.5pp —— 这是帕累托改进，本项目唯一一个双向占优的结果。**")
io.open("README.md","w",encoding="utf-8").write(r)
print("README synced")
