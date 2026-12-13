import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
old = '''          "$PY _pareto.py        # H=1024 帕累托前沿",'''
new = '''          "$PY _pareto_au.py     # 样本效率轴：acc vs 并集（抗坍缩 vs 坍缩）",
          "$PY timing_abba.py     # 同进程 ABBA 交错计时（需独占 CPU）",
          "$PY timing_abba_block.py  # 块级稀疏 vs 稠密",
          "$PY _abba_opt.py       # 三次优化的端到端对比",
          "$PY stamp_doc.py       # 给文档打 SHA256 戳（复核绑定版本）",
          "$PY stamp_doc.py --check  # 防篡改：改动后即 MISMATCH",'''
assert old in s
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("repro list updated")
