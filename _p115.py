import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
fixes = [
 ('"并给出 H=1024、f=0.1%% 时并集只有 1.36%%、约 14 个单元在发放、acc 0.121。",',
  '"并给出 H=1024、f=0.1% 时并集只有 1.36%、约 14 个单元在发放、acc 0.121。",'),
 ('"按 §1c 的 2×2 消融，正是「阈值不参与梯度」这一格会让放电坍缩到 2%% 量级。", ""]',
  '"按 §1c 的 2×2 消融，正是「阈值不参与梯度」这一格会让放电坍缩到 2% 量级。", ""]'),
 ('"同一放电率 f=0.1%%、阈值带梯度 + STE 的实现，重测结果：", "",',
  '"同一放电率 f=0.1%、阈值带梯度 + STE 的实现，重测结果：", "",'),
 ('"对照旧读数（`eventx@0.001`，阈值 detach）：H=512 并集 4.85%%、H=1024 并集 **1.36%%**、acc 0.121。", ""]',
  '"对照旧读数（`eventx@0.001`，阈值 detach）：H=512 并集 4.85%、H=1024 并集 **1.36%**、acc 0.121。", ""]'),
]
for a, b in fixes:
    assert a in s, a[:50]
    s = s.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("4 plain-string %% fixed")
