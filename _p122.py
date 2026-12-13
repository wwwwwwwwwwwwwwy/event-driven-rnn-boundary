import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "§4b 复测" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # §4b 复测（坍缩撤稿）
    cr = load("results/collapse_recheck.json")
    doc4b = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
    if cr:
        for H, ea, eu in ((512, 0.200, 5.69), (1024, 0.251, 5.28)):
            rs = [r for r in cr if r["H"] == H]
            if rs:
                check("§4b H=%d acc" % H, ea, np.mean([r["acc"] for r in rs]), 2e-3)
                check("§4b H=%d 并集" % H, eu, 100 * np.mean([r["union"] for r in rs]), 0.06)
                check("§4b H=%d distinct" % H, 1.0, np.mean([r["distinct"] for r in rs]), 1e-6)
        ok = all(r["distinct"] >= 0.99 for r in cr)
        (PASS if ok else FAIL).append("§4b 全部单元都发过火（无坍缩）")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§4b 全部单元都发过火", ok))
    stale = "精确 top-K 会引发「放电集合坍缩」"
    ok = stale not in doc4b
    (PASS if ok else FAIL).append("§4b 旧结论标题已不存在")
    print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§4b 旧结论标题已撤", ok))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§4b checks added")
