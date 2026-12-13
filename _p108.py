import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
junk = '''        for lbl, c in (("✅", "✅", c00), ("✅", "❌", c01), ("❌", "✅", c10), ("❌", "❌", c11)):
            pass
'''
assert junk in s
s = s.replace(junk, "", 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("dead loop removed")
