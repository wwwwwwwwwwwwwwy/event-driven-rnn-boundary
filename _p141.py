import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''          "$PY _abba_b.py        # ABBA：dense vs eventb（H 由环境变量给）",'''
new = '''          "$PY _abba_b.py        # ABBA：dense vs eventb（H 由环境变量给）",
          "# 宽度外推（§4c），PowerShell：",
          "$env:H=4096; $env:N_BLOCKS=8; $env:STEPS_PER_BLOCK=120; $env:SEED=1; $env:OUT_JSON='results/timing_abba_eventb_h4096_seed1.json'; $PY _abba_b.py",'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§10 width command added")
