import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''        rows = (("✅", "✅（不 detach）", c00), ("✅", "❌（detach）", c01),
                ("❌", "✅", c10), ("❌", "❌", c11))'''
new = '''        rows = (("有", "有（不 detach）", c00), ("有", "无（detach）", c01),
                ("无", "有", c10), ("无", "无", c11))'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("emoji -> 有/无")
