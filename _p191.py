import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''                        L.append("| %s | %g | %.3f | %.1f%% |"
                                 % (r["arch"], r["lr"], r["acc"], 100 * r["union"]))'''
new = '''                        L.append("| %s | %g | %.3f | %.1f%% |"
                                 % (r["arch"], r["lr"], r["acc"],
                                    100 * r.get("union", 1.0)))'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("union key optional")
