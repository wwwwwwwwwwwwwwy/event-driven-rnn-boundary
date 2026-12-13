import io
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()
if "§9b" in s: print("already"); raise SystemExit
anchor = '''    # §6 参数表'''
block = '''    # §9b 天花板
    pf = load("results/profile_h1024.json")
    ab = load("results/timing_abba.json")
    if pf and ab:
        check("§9b top-K 单步", 7.89, pf["topk_per_step"], 0.05)
        check("§9b 前向小计", 13.60, pf["forward_total"], 0.15)
        ceil = ab["event_mean"] - pf["topk_per_step"] * pf["T"] * 0.9
        check("§9b 天花板 event ms", 70.0, ceil, 0.5)
        check("§9b 天花板比值", 0.89, ab["dense_mean"] / ceil, 5e-3)
        ok = ab["dense_mean"] / ceil < 1.0
        (PASS if ok else FAIL).append("§9b 天花板仍 <1（排序免费也翻不过来）")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
              "§9b 天花板 <1（即使排序免费）", ok))

'''
assert anchor in s
s = s.replace(anchor, block + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
print("§9b checks added")
