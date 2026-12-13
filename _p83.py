import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
bad = '并集从 2.2%% 涨到 9.6%% 的原因'
assert bad in s, "anchor missing"
s = s.replace(bad, '并集从 2.2% 涨到 9.6% 的原因')
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("literal %% fixed (plain string, not format string)")
