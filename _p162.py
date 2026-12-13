import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''          "$env:H=4096; $env:N_BLOCKS=8; $env:STEPS_PER_BLOCK=120; $env:SEED=1; $env:OUT_JSON='results/timing_abba_eventb_h4096_seed1.json'; $PY _abba_b.py",'''
new = '''          "$env:H=4096; $env:N_BLOCKS=8; $env:STEPS_PER_BLOCK=120; $env:SEED=1; $env:OUT_JSON='results/timing_abba_eventb_h4096_seed1.json'; $PY _abba_b.py",
          "$PY _acc_h4096.py   # H=4096 的精度：先给 dense 扫 lr（1e-4/3e-4/5e-4），再比 eventb",'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§10 acc script added")
