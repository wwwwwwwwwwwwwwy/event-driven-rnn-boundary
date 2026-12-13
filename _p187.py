import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '"同实现在 f=0.5%% 与 1%% 上的 acc-vs-并集见 §5e，但那里没有做 2×2 消融。",'
new = '"同实现在 f=0.5% 与 1% 上的 acc-vs-并集见 §5e，但那里没有做 2×2 消融。",'
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("fixed")
