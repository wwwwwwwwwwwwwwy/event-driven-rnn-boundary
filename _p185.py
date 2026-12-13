import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '"有 STE 的臂只测了 f=0.2%，更高放电率尚未测。"'
new = '"有 STE 的臂在 §5e 里补测了 f=0.5% 与 1%。"'
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§5 stale caveat fixed")
