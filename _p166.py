import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '"| 可外推到真实数据/大模型 | ❌ 合成任务、CPU、H≤2048（实测）、未与 transformer 比规模 |", "",'
new = '"| 可外推到真实数据/大模型 | ❌ 合成任务、CPU、H≤4096（实测）、单层循环、未与 transformer 比规模 |", "",'
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§7 H limit updated")
