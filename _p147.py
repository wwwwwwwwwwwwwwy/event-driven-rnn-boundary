import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()

# F11-a: 恒真项改成真重算（由 topk/matmul/where/sigmoid 分量求和）
old = '''        check("§9b 前向小计", pf["forward_total"], pf["forward_total"], 0.01)'''
new = '''        _recomp = (pf["topk_per_step"] + pf["matmul_per_step"]
                   + pf["where_tanh_per_step"] + pf["sigmoid_per_step"])
        check("§9b 前向小计（由四个分量重算）", pf["forward_total"], _recomp, 0.02)'''
assert old in s
s = s.replace(old, new, 1)

# F11-b: 容差收紧 0.05 -> 0.01
old2 = '''                check("§4b eventx@0.001 并集(H=1024)", 1.4, 100 * e1[0]["union"], 0.05)'''
new2 = '''                check("§4b eventx@0.001 并集(H=1024)", 1.36, 100 * e1[0]["union"], 0.01)'''
assert old2 in s
s = s.replace(old2, new2, 1)

# F6: §9c 的断言标签不再替「上界」背书
old3 = '''        ok = ce["ceilings"]["0.01"] > 1.0
        (PASS if ok else FAIL).append("§9c 架构上限 >1（与实现无关）")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
              "§9c 架构上限 1.47 >1（与当前实现无关）", ok))'''
new3 = '''        ok = ce["ceilings"]["0.01"] > 1.0
        (PASS if ok else FAIL).append("§9c 算术推演值 >1（仅当算术练习，不作上界）")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
              "§9c 算术推演 1.47 >1（不作上界）", ok))
        # 反回退：文档不得再把 1.42/1.47 称作上界
        _d9 = io.open(DOC, encoding="utf-8").read()
        for bad in ("与实现无关的上界", "架构上限是", "上限 1.42"):
            ok2 = bad not in _d9
            (PASS if ok2 else FAIL).append("反回退：§9c 不得称上界（%s）" % bad)
            print("%s  %-46s %s" % ("PASS" if ok2 else "FAIL",
                  "反回退：§9c 无「%s」" % bad, ok2))'''
assert old3 in s
s = s.replace(old3, new3, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("verify_doc: tautology fixed, tolerance tightened, 9c labels de-upgraded")
