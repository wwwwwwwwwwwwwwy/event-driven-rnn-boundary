import io
p = "_acc_h4096.py"; s = io.open(p, encoding="utf-8").read()
old = 'CFG = [("dense", 1e-4), ("dense", 3e-4), ("dense", 5e-4), ("eventb@0.002", 5e-4)]'
new = ('CFG = [("dense", 3e-4), ("dense", 5e-4), ("eventb@0.002", 5e-4)]\n'
       '# dense@1e-4 的 0.059 已由 ABBA 那次跑给出（同协议：seed 1、960 步、rng 1235），不重复跑')
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("CFG reduced to 3")
