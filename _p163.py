import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
fixes = [
# 参数口径与 §6 统一
('"| dense | %.3f ± %.3f | 1148928 |" % (da, dsa),',
 '"| dense | %.3f ± %.3f | 1165328（含读出层，同 §6） |" % (da, dsa),'),
# eventx 的并集标注来源
('"| eventx@0.002 | 2.2% | 62.41 ± 2.32 | 77.12 ± 8.05 | 0.816 |"',
 '"| eventx@0.002 | 2.2%（来自 §5 的 `pareto_acc_union.json`，非本次 ABBA） | 62.41 ± 2.32 | 77.12 ± 8.05 | 0.816 |"'),
('"| eventb@0.002 | 8.66% | 59.09 ± 0.71 | 82.16 ± 0.93 | **0.719** |"',
 '"| eventb@0.002 | 8.66%（本次 ABBA 实测） | 59.09 ± 0.71 | 82.16 ± 0.93 | **0.719** |"'),
# 边界条件的范围
('"所以本文的边界条件是：**H≤2048 事件臂更慢，H=4096 更快约 %.0f%%**（详见 §4c）。"\n                        % (100 * (_h4096["ratio_mean"] - 1)),',
 '"所以本文的边界条件是：**H≤2048 事件臂更慢，H=4096 快 5.0%~7.5%**（详见 §4c）。",'),
# §0b 标题
('"## 0b. 唯一经 ABBA 验证的正向结果：块级稀疏"',
 '"## 0b. 另一个经 ABBA 验证的正向结果：块级稀疏"'),
]
for a, b in fixes:
    assert a in s, a[:60]
    s = s.replace(a, b, 1)

# 在 §0 的宽度段后面补一行完整的宽度序列
old = '''            _txt.append("所以本文的边界条件是：**H≤2048 事件臂更慢，H=4096 快 5.0%~7.5%**（详见 §4c）。")'''
new = '''            _txt.append("所以本文的边界条件是：**H≤2048 事件臂更慢，H=4096 快 5.0%~7.5%**（详见 §4c）。")
            _w512 = load("results/timing_abba_eventb_h512.json")
            _seq = []
            if _w512:
                _seq.append("%.3f（H=512）" % _w512["ratio_mean"])
            _seq.append("0.719（H=1024，eventb）")
            _seq.append("0.924（H=2048）")
            _seq.append("1.075 / 1.050（H=4096，两次跑）")
            _txt.append("完整宽度序列（dense/event，ABBA）：" + " → ".join(_seq) + "。")
            _txt.append("**注意 H=512 是 0.534 而不是早先写的 0.748**——那个数来自两次 lr 扫描的拼接，已撤稿（§4）。")'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§0 patched: param口径, union sources, width series, 0b title")
