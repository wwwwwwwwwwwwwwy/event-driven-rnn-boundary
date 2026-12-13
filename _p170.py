import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "acc_h4096" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # §4c H=4096 精度校准
    a4 = load("results/acc_h4096.json")
    if a4:
        _d4 = io.open(DOC, encoding="utf-8").read()
        for r in a4:
            want = "%.3f" % r["acc"]
            ok = want in _d4
            (PASS if ok else FAIL).append("§4c 文档含 H=4096 %s lr=%g 的 acc" % (r["arch"], r["lr"]))
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "§4c 含 %s@%g acc" % (r["arch"], r["lr"]), want))
        _dk = [r for r in a4 if r["arch"] == "dense"]
        if _dk:
            best = max(r["acc"] for r in _dk)
            ok = best > 0.15
            (PASS if ok else FAIL).append("§4c 稠密在 H=4096 已被 lr 校准到能学会")
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "§4c 稠密 H=4096 已学会（best %.3f）" % best, ok))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("acc_h4096 checks added (conditional)")
