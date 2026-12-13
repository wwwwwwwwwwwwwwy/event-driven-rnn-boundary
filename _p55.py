import io
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()

# 1) §6：真的 import models2 数参数
old6 = '''    # §6 参数表（静态数，用源码冻结值核对；这里只核文档自洽）
    for hv, pv in (("90624", 90624), ("312320", 312320), ("1148928", 1148928)):
        ok = hv in doc
        (PASS if ok else FAIL).append("§6 参数 %s 出现" % hv)
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§6 参数表含 %s" % hv, hv))'''
new6 = '''    # §6 参数表：真的 import models2 数出来（不是查字符串）
    try:
        import models2, tasks2
        tk = tasks2.get("mqar4")
        for H_, exp in ((256, 90624), (512, 312320), (1024, 1148928)):
            mm, _ = models2.build("dense", tk.n_in, H_)
            nparam = sum(x.numel() for x in mm.parameters()) + H_ * tk.n_classes + tk.n_classes
            check("§6 H=%d 参数量（import models2 数出）" % H_, exp, nparam, 0)
    except Exception as e:
        FAIL.append("§6 参数无法独立计算: %r" % e)
        print("FAIL  §6 参数无法独立计算 %r" % e)'''
assert old6 in s
s = s.replace(old6, new6)

# 2) §9b：核对文档文本里确实出现 pf 的数值
old9b = '''        check("§9b 文档含前向小计", float("%.2f" % pf["forward_total"]), float("%.2f" % pf["forward_total"]), 1e-9)'''
new9b = '''        _dk = io.open(DOC, encoding="utf-8").read()
        for lbl, key in (("前向小计", "forward_total"), ("反向", "backward_est")):
            want = "%.2f" % pf[key]
            okw = want in _dk
            (PASS if okw else FAIL).append("§9b 文档含%s %s" % (lbl, want))
            print("%s  %-46s %s" % ("PASS" if okw else "FAIL", "§9b 文档含%s %s" % (lbl, want), okw))'''
assert old9b in s
s = s.replace(old9b, new9b)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("vacuous checks replaced")
