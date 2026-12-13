import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
fixes = [
 ('_trend.append("0.719（H=1024，并集 8.66%%）")', '_trend.append("0.719（H=1024，并集 8.66%）")'),
 ('"机理与 §5b 的分解一致：并集随宽度几乎不变（H=1024 是 8.66%%，H=4096 是 8.33%%），"',
  '"机理与 §5b 的分解一致：并集随宽度几乎不变（H=1024 是 8.66%，H=4096 是 8.33%），"'),
]
for a, b in fixes:
    assert a in s, a[:50]
    s = s.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("fixed")
