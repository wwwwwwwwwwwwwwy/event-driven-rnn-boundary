import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''              "| STE | thr 带梯度 | acc | 并集 | ms/step |", "|---|---|---|---|---|"]'''
new = '''              "| STE | thr 带梯度 | acc | 并集 |", "|---|---|---|---|"]'''
assert old in s
s = s.replace(old, new, 1)
old2 = '''                L.append("| %s | %s | %.3f ± %.3f | %.1f%% | %.1f |"
                         % (a, b, c[0], c[1], 100 * c[2], c[3]))'''
new2 = '''                L.append("| %s | %s | %.3f ± %.3f | %.1f%% |"
                         % (a, b, c[0], c[1], 100 * c[2]))'''
assert old2 in s
s = s.replace(old2, new2, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§1c ms column dropped (timing belongs to ABBA sections)")
