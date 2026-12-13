import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '那次并集是 **9.55%%**；'
new = '那次并集是 **9.55%**；'
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("fixed")
