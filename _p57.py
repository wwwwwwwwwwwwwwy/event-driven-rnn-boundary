import io
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()
old = '''        for H_, exp, exp_with_head in ((256, 90624, 94736), (512, 312320, 320528), (1024, 1148928, 1165312)):'''
new = '''        for H_, exp in ((256, 90624), (512, 312320), (1024, 1148928)):
            exp_with_head = exp + H_ * tk.n_classes + tk.n_classes'''
assert old in s
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("expected now derived, not hardcoded")
