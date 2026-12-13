import io, os
p = r"D:\OpenCode\config\memory\learned.md"
row = ("- 2026-12-12 [原话]：**可以生成无限个智能体**，应主动用子代理并行推进，不要单线程硬扛 "
       "← YG 明确指示；并行时注意 CPU 竞争（长训练任务限 THREADS，子代理只做代码/文献/微基准）")
s = io.open(p, encoding="utf-8").read() if os.path.exists(p) else ""
if "可以生成无限个智能体" not in s:
    io.open(p, "w", encoding="utf-8").write(s.rstrip() + "\n" + row + "\n")
    print("已记入 learned.md")
else:
    print("已存在")
print("bytes:", len(io.open(p, encoding="utf-8").read().encode("utf-8")))
