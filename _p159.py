import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "ABBA 宽度序列" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # ABBA 宽度序列（H=512 真测）
    for _lbl, _p, _want in (("eventb", "results/timing_abba_eventb_h512.json", 0.534),
                            ("eventx", "results/timing_abba_eventx_h512.json", 0.618)):
        _d = load(_p)
        if _d:
            check("§4 H=512 %s ratio" % _lbl, _want, _d["ratio_mean"], 1e-3)
            ok = _d["ratio_ci"][1] < 1.0
            (PASS if ok else FAIL).append("§4 H=512 %s 仍更慢（CI 上界 <1）" % _lbl)
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "§4 H=512 %s CI 上界 <1" % _lbl, _d["ratio_ci"][1]))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("inserted")
