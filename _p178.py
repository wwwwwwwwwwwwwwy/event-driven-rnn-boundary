import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''                _acc4 = load("results/acc_h4096.json")'''
new = '''                _acc4 = load("results/acc_h4096.json")
                _probe4 = load("results/acc_h4096_probe.json")
                if _probe4:
                    _acc4 = (_acc4 or []) + [r for r in _probe4
                                             if not any(abs(r["lr"] - q["lr"]) < 1e-12 and r["arch"] == q["arch"]
                                                        for q in (_acc4 or []))]'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("4c merges probe file")
