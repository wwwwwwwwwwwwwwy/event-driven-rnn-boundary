import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '"| 墙钟普遍收益 | ⚠️ **有边界条件**：H=512（0.748×）、H=1024（0.816× / 0.719×）、H=2048（0.924×）都更慢，**H=4096 反而更快（1.075×，见 §4c）**。所以「普遍更快」仍不成立，但「在足够大的宽度上更快」有实测支持 |",'
new = '"| 墙钟普遍收益 | ⚠️ **有边界条件**：H=512（0.534× / 0.618×）、H=1024（0.816× / 0.719×）、H=2048（0.924×）都更慢，**H=4096 反而更快（1.075× 与复核 1.050×，见 §4c）**。所以「普遍更快」不成立，但「在 H=4096 更快」有两次独立 ABBA 支持 |",'
assert old in s
s = s.replace(old, new, 1)
old2 = '"这条曲线在已发表文献里没有对照，但它记录的是负结果与边界条件，不是一个可用的加速方案。", ""]'
new2 = '"这条曲线在已发表文献里没有对照；它记录的是边界条件、一个宽度上的正向结果，以及一条被撤回的错误结论。", ""]'
assert old2 in s
s = s.replace(old2, new2, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§7 stale 0.748 removed")
