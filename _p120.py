import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''          "$PY _pareto_au.py     # 样本效率轴：acc vs 并集（抗坍缩 vs 坍缩）",'''
new = '''          "$PY _pareto_au.py     # 样本效率轴：acc vs 并集（坍缩臂）",
          "$PY _pareto_fix.py    # 抗坍缩臂：偏置单独 lr + STE",
          "$PY _ablation.py      # 2×2 消融：STE × 阈值是否 detach（§1c）",
          "$PY _collapse_recheck.py  # §4b 复测：f=0.1% 到底塌不塌",
          "$PY _selcost.py       # 选择成本分解：kthvalue 占前向多少",
          "$PY _abba_b.py        # ABBA：dense vs eventb（H 由环境变量给）",'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§10 command list updated")
