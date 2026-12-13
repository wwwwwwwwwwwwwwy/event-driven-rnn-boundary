import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
fixes = [
 ('"§4 的两个点（512、1024）用的是坍缩臂。换成有 STE、并集约 9%% 的 `eventb` 再往上测：", "",',
  '"§4 的两个点（512、1024）用的是坍缩臂。换成有 STE、并集约 9% 的 `eventb` 再往上测：", "",'),
 ('"| H | 并集 | dense ms | event ms | dense/event | 95%% CI |", "|---|---|---|---|---|---|"]',
  '"| H | 并集 | dense ms | event ms | dense/event | 95% CI |", "|---|---|---|---|---|---|"]'),
]
for a, b in fixes:
    assert a in s, a[:50]
    s = s.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§4c plain %% fixed")
