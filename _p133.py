import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''          "已知事件臂墙钟是 **0.816**（慢 22.6%）。抗坍缩只能把它变得更小，不可能变回 >1。",
          "**所以「修坍缩」这个方向在逻辑上救不了墙钟**——它改善精度，但让并集变大、墙钟更慢。",'''
new = '''          "已知事件臂墙钟：H=1024 是 **0.719**（并集 8.66%），H=2048 是 **0.924**（并集 8.08%）。",
          "把并集从 8% 推到 12%（完全均匀）会把比值再压低约 30%；而增加宽度会把它抬高（§4c）。",
          "**两条力量方向相反**，所以「修放电分布」既不是免费的，也不是唯一变量。", "",
          "**单独修放电分布救不了墙钟**——它改善精度，但让并集变大、墙钟更慢。",'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§9 tail patched")
