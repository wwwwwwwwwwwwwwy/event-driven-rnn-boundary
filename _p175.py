import io
p = "README.md"; s = io.open(p, encoding="utf-8").read()
old = "| 样本效率帕累托 | ❌ 坍缩臂的精度不随放电率上升（0.160/0.135/0.138）；有 STE 的臂精度更高（0.280）但墙钟更差，稠密在两轴占优 |"
new = "| 样本效率帕累托 | ⚠️ **有曲线但几乎是平的**：可用配置 0.288@9.87% → 0.301@20.45% → 0.306@34.08%，并集涨 3.45 倍只换 0.018 acc；稠密 0.312@100% |"
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("README table row updated")
