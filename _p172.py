import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '"把它和稠密（acc 0.312、并集 100%%）放在同一张图上，就是这个机制的**样本效率边界**。", ""]'
new = '"把它和稠密（acc 0.312、并集 100%）放在同一张图上，就是这个机制的**样本效率边界**。", ""]'
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("fixed")
