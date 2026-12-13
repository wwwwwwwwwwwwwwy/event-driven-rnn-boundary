import io
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()
if "§9" in s:
    print("already"); raise SystemExit
anchor = '''    # §6 参数表'''
block = '''    # §9 决策记录
    dec = load("results/decision_nocollapse.json")
    if dec:
        check("§9 实测 Beff", 47.4, dec["Beff_now"], 0.1)
        check("§9 p", 0.202, 100 * dec["p"], 5e-3)
        check("§9 Beff=64 时并集", 12.14, 100 * dec["U_beff64"], 0.05)
        # 单调性：并集随 Beff 单调增
        ps = [1 - (1 - dec["p"]) ** b for b in (dec["Beff_now"], 55, 60, 64)]
        ok = all(ps[i] < ps[i + 1] for i in range(len(ps) - 1))
        (PASS if ok else FAIL).append("§9 并集随 Beff 单调增")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§9 并集随有效 batch 单调增", ok))

'''
assert anchor in s
s = s.replace(anchor, block + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
print("§9 checks added")
