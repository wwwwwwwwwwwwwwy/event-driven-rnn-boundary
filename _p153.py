import io
p = "README.md"; s = io.open(p, encoding="utf-8").read()
fixes = [
("**成因**：放电在样本间高度相关，少数神经元被反复选中。所以任何「f → 并集」的换算都必须实测。",
 "**成因**：同一步之内，不同样本的激活高度重叠（同一批单元同时对多个样本发放），所以并集增长比 iid 慢。\n"
 "这与 §3 的撤稿**不矛盾**：整个训练过程里 100% 的单元都发过火，只是每一步由一小撮单元同时服务全部样本，\n"
 "而这一小撮会随时间换人。所以任何「f → 并集」的换算都必须实测。"),
("要让节省盖过开销，并集必须 <1%；但并集一低就坍缩、精度就崩。**这是死结，不是调参空间。**",
 "要让节省盖过开销，并集必须 <1%；但**精度与并集同向**——坍缩臂 2.2% 并集只到 acc 0.160，\n"
 "而阈值带梯度的实现要到 9.9% 并集才有 0.288（§3b）。**这才是死结，不是调参空间。**"),
("`verify_doc.py` 机械核对 125 项", "`verify_doc.py` 机械核对 137 项"),
("$PY verify_doc.py      # 文档数字 vs results/*.json，125 项",
 "$PY verify_doc.py      # 文档数字 vs results/*.json，137 项"),
]
n = 0
for a, b in fixes:
    if a in s:
        s = s.replace(a, b, 1); n += 1
    else:
        print("MISS:", a[:50])
io.open(p, "w", encoding="utf-8").write(s)
print("README patched:", n, "of", len(fixes))
