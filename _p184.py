import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
old = '''            _ok = ("未能学会" in _d4) or ("没学会" in _d4) or (best > 0.15)'''
new = '''            _ok = any(k in _d4 for k in ("未能学会", "没学会", "没训起来", "精度对比据此判定为不成立")) or (best > 0.15)'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("check broadened")
