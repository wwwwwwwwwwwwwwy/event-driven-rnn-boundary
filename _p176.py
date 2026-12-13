import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "§5e 可用配置" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # §5e 可用配置的 acc-vs-并集
    pfu = load("results/pareto_f_usable.json")
    if pfu:
        for f, ea, eu in ((0.002, 0.288, 9.87), (0.005, 0.301, 20.45), (0.01, 0.306, 34.08)):
            rs = [r for r in pfu if abs(r["f"] - f) < 1e-12]
            if rs:
                check("§5e f=%g acc" % f, ea, np.mean([r["acc"] for r in rs]), 3e-3)
                check("§5e f=%g 并集" % f, eu, 100 * np.mean([r["union"] for r in rs]), 0.06)
        _g = [r for r in pfu if abs(r["f"] - 0.002) < 1e-12]
        _h = [r for r in pfu if abs(r["f"] - 0.01) < 1e-12]
        if _g and _h:
            _du = np.mean([r["union"] for r in _h]) / np.mean([r["union"] for r in _g])
            _da = np.mean([r["acc"] for r in _h]) - np.mean([r["acc"] for r in _g])
            ok = _du > 3.0 and _da < 0.05
            (PASS if ok else FAIL).append("§5e 并集涨 >3× 而 acc 涨 <0.05（曲线几乎是平的）")
            print("%s  %-46s %.2f× / %+.3f" % ("PASS" if ok else "FAIL",
                  "§5e 并集涨 3×+ 而 acc 几乎不动", _du, _da))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§5e checks added")
