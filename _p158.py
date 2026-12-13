import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "§4 H=512" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # §4 宽度序列（ABBA）
    for _lbl, _p, _want in (("eventb", "results/timing_abba_eventb_h512.json", 0.534),
                            ("eventx", "results/timing_abba_eventx_h512.json", 0.618)):
        _d = load(_p)
        if _d:
            check("§4 H=512 %s ratio" % _lbl, _want, _d["ratio_mean"], 1e-3)
            ok = _d["ratio_ci"][1] < 1.0
            (PASS if ok else FAIL).append("§4 H=512 %s 仍更慢（CI 上界 <1）" % _lbl)
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "§4 H=512 %s CI 上界 <1" % _lbl, _d["ratio_ci"][1]))
    _rd4 = io.open("README.md", encoding="utf-8").read()
    ok = "0.748×" not in _rd4.split("撤稿")[-1] if "撤稿" in _rd4 else True
    (PASS if ok else FAIL).append("README 不再把 0.748 当测量值")
    print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "README 0.748 仅出现在撤稿段", ok))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§4 H=512 checks added")
