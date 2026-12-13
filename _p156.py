import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
fixes = [
('"**读数一：没有 STE 时，阈值带不带梯度完全没有区别**"',
 '"**读数一：没有 STE 时，阈值带不带梯度在 acc 与并集上没有区别**"'),
('"（两格同为 %.3f / %.1f%%）。" % (c10[0], 100 * c10[2]),',
 '"（两格同为 %.3f / %.1f%%，逐 run 在 4 位小数上一致；只有 ms 不同）。" % (c10[0], 100 * c10[2]),'),
('"阈值梯度**无处可流**。所以这两格是同一个模型。", ""]',
 '"阈值梯度**无处可流**——两格在功能上是同一个模型（只有计时噪声不同）。", ""]'),
('"训练结束时**发过火的单元占 %.1f%%**——不存在「其余永不发放」。" % (100 * d), ""]',
 '"训练全程（含末次评测那一遍）**发过火的单元占 %.1f%%**——不存在「其余永不发放」。" % (100 * d), ""]'),
]
for a, b in fixes:
    assert a in s, a[:60]
    s = s.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("P2 wording fixes")
