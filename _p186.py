import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''          "**这条发现的限制**：surrogate 温度 τ=0.1 全程固定未调；只测了 f=0.002、H=1024、900 步；",'''
new = '''          "**这条发现的限制**：surrogate 温度 τ=0.1 全程固定未调；2×2 消融只在 f=0.002、H=1024、900 步上做。",
          "同实现在 f=0.5%% 与 1%% 上的 acc-vs-并集见 §5e，但那里没有做 2×2 消融。",'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("1c limitation updated")
