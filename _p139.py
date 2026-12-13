import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '"| 墙钟普遍收益 | ❌ H=512（0.748×）、H=1024（0.816× / 0.719×）、H=2048（0.924×）**全部更慢**；比值随宽度上行但没越过 1（§4c）；§9c 的 1.42× 已从「上界」下调为「假设性推演」 |",'
new = '"| 墙钟普遍收益 | ⚠️ **有边界条件**：H=512（0.748×）、H=1024（0.816× / 0.719×）、H=2048（0.924×）都更慢，**H=4096 反而更快（1.075×，见 §4c）**。所以「普遍更快」仍不成立，但「在足够大的宽度上更快」有实测支持 |",'
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§7 wall-clock row updated to conditional")
