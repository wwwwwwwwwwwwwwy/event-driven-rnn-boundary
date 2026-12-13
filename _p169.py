import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''### 5b. 墙钟：并集 8.66% 仍然比稠密慢 1.39 倍", "",'''
if old not in s:
    old = '''"### 5b. 墙钟：并集 8.66% 仍然比稠密慢 1.39 倍", "",'''
assert old in s, "anchor missing"
new = old
s = s.replace(old, new, 1)
# 在 §5b 第一段后插入口径说明
anchor2 = '''          "同进程 ABBA，8 块 × 120 步，H=1024，batch=64：", "",'''
assert anchor2 in s
add = '''          "同进程 ABBA，8 块 × 120 步，H=1024，batch=64。", "",
                      "**并集口径说明**：这里的 8.66% 取自 ABBA 跑的 warmup 之后（约 20 步）；"
                      "§5a 里同一个 `eventb@0.002` 写 9.6%，那是训练 900 步后的值。"
                      "两者差约 10%，属于训练过程中放电集合的自然漂移，不是矛盾。", "",'''
s = s.replace(anchor2, add, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("5b union-口径 note added")
