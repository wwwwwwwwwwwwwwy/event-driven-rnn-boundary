import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''                      % (100 * (1 - 1 / _hi), 100 * (1 - 1 / _lo)),'''
new = '''                      % (100 * (1 - 1 / _lo), 100 * (1 - 1 / _hi)),'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("order fixed")
