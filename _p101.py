import io
p = "README.md"; s = io.open(p, encoding="utf-8").read()
pairs = [
 ("$PY verify_doc.py      # 文档数字 vs results/*.json，32 项",
  "$PY verify_doc.py      # 文档数字 vs results/*.json，104 项"),
 ("| 事件驱动更快 | ❌ 慢 22.6%，CI [0.767, 0.862] |",
  "| 事件驱动更快 | ❌ 慢 22.6%（0.816）；并集提到 8.66% 时慢 39%（0.719） |"),
 ("| 样本效率帕累托 | ❌ 两版均因机制失败（饱和 / 坍缩） |",
  "| 样本效率帕累托 | ❌ 坍缩臂的精度不随放电率上升（0.160/0.135/0.138）；有 STE 的臂精度更高（0.280）但墙钟更差，稠密在两轴占优 |"),
 ("BRAINALG_RESULTS.md     结论文档（§0–§9，数字全部由 JSON 生成）",
  "BRAINALG_RESULTS.md     结论文档（§0–§10，数字全部由 JSON 生成）"),
 ("models2.py              dense / EventRNN（top-K 与控制器两版）/ EventFastRNN",
  "models2.py              dense / EventRNN / EventFastRNN（eventx）/ EventBalRNN（eventb）"),
]
for a, b in pairs:
    assert a in s, a
    s = s.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("README patched: %d spots" % len(pairs))
