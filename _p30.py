import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
old = '''            if pr["ci_crosses_0"]:
                L += ["> **CI 跨 0：精度不可区分。** 结合墙钟 %.3f×（CI 不含 1），"
                      "这是本项目唯一「更快且精度不降」的配置。" % babba["block8"]["ratio_vs_dense"][0], ""]
            else:
                L += ["> CI 不含 0：精度有显著差异，应写成纯权衡。", ""]'''
new = '''            if pr["ci_crosses_0"]:
                L += ["> **CI 跨 0：精度不可区分。** 结合墙钟 %.3f×（CI 不含 1），"
                      "这是本项目唯一「更快且精度不降」的配置。" % babba["block8"]["ratio_vs_dense"][0], ""]
            elif pr["diff"] < 0:
                L += ["> **CI 不含 0 且方向为负（dense − block < 0）：块级稀疏的精度显著更高。**",
                      "> 结合墙钟 %.3f×（CI 不含 1），**它在两个维度上同时优于稠密——这是帕累托改进。**"
                      % babba["block8"]["ratio_vs_dense"][0],
                      "> 这是本项目唯一一个双向占优的结果。", ""]
            else:
                L += ["> CI 不含 0 且方向为正：块级稀疏精度显著更低，应写成纯权衡。", ""]'''
assert old in s
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)
print("0b verdict logic fixed for negative diff")
