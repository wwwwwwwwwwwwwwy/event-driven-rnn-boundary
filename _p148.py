import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
old = '''        _recomp = (pf["topk_per_step"] + pf["matmul_per_step"]
                   + pf["where_tanh_per_step"] + pf["sigmoid_per_step"])
        check("§9b 前向小计（由四个分量重算）", pf["forward_total"], _recomp, 0.02)'''
new = '''        # forward_total 是「整段前向」= 每步四分量之和 × T；分量本身是 ms/step
        _recomp = (pf["topk_per_step"] + pf["matmul_per_step"]
                   + pf["where_tanh_per_step"] + pf["sigmoid_per_step"]) * pf["T"]
        check("§9b 前向小计（四分量×T 重算）", pf["forward_total"], _recomp, 0.02)'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("check fixed: components are per-step, multiply by T")
