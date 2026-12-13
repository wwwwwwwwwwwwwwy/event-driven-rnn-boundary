import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
fixes = [
('"| dense | %.3f ± %.3f | 1148928 |" % (da, dsa),',
 '"| dense | %.3f ± %.3f | 1165328（含读出层，同 §6） |" % (da, dsa),'),
('''                  "| eventx@0.002 | 2.2%% | %.2f ± %.2f | %.2f ± %.2f | %.3f |"''',
 '''                  "| eventx@0.002 | 2.2%%（来自 §5 的 `pareto_acc_union.json`，非本次 ABBA） | %.2f ± %.2f | %.2f ± %.2f | %.3f |"'''),
('''                  "| eventb@0.002 | %.2f%% | %.2f ± %.2f | %.2f ± %.2f | **%.3f** |"''',
 '''                  "| eventb@0.002 | %.2f%%（本次 ABBA 实测） | %.2f ± %.2f | %.2f ± %.2f | **%.3f** |"'''),
('"## 0b. 唯一经 ABBA 验证的正向结果：块级稀疏"',
 '"## 0b. 另一个经 ABBA 验证的正向结果：块级稀疏"'),
('''            _txt.append("所以本文的边界条件是：**H≤2048 事件臂更慢，H=4096 快 5.0%~7.5%**（详见 §4c）。")''',
 '''            _txt.append("所以本文的边界条件是：**H≤2048 事件臂更慢，H=4096 快 5.0%~7.5%**（详见 §4c）。")
            _w512 = load("results/timing_abba_eventb_h512.json")
            _seq = []
            if _w512:
                _seq.append("%.3f（H=512）" % _w512["ratio_mean"])
            _seq.append("0.719（H=1024）")
            _seq.append("0.924（H=2048）")
            _seq.append("1.075 / 1.050（H=4096，两次跑）")
            _txt.append("完整宽度序列（dense/event，ABBA）：" + " → ".join(_seq) + "。")
            _txt.append("**H=512 真值是 0.534，不是早先写的 0.748**——后者来自两次 lr 扫描的拼接，已撤稿（§4）。")'''),
]
for a, b in fixes:
    assert a in s, a[:60]
    s = s.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§0 patched")
