import io
p = "README.md"; s = io.open(p, encoding="utf-8").read()
fixes = [
 ("`verify_doc.py` 机械核对 104 项", "`verify_doc.py` 机械核对 125 项"),
 ("$PY verify_doc.py      # 文档数字 vs results/*.json，104 项",
  "$PY verify_doc.py      # 文档数字 vs results/*.json，125 项"),
 ("| 事件驱动更快 | ❌ 慢 22.6%（0.816）；并集提到 8.66% 时慢 39%（0.719） |",
  "| 事件驱动更快 | ❌ 慢 22.6%（0.816）；并集 8.66% 时慢 39%（0.719）；H=2048 时 0.924（仍慢，但趋势朝 1 走） |"),
 ("| 可外推到真实数据或大模型 | ❌ 合成任务、CPU、H≤1024、未与 transformer 比规模 |",
  "| 可外推到真实数据/大模型 | ❌ 合成任务、CPU、H≤2048（实测）、未与 transformer 比规模 |"),
]
n = 0
for a, b in fixes:
    if a in s:
        s = s.replace(a, b, 1); n += 1
    else:
        print("MISS:", a[:40])
io.open(p, "w", encoding="utf-8").write(s)
print("README patched:", n, "of", len(fixes))
