import io
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()
if "§9e" in s: print("already"); raise SystemExit
anchor = '''    # §6 参数表'''
block = '''    # §9e 第二次优化
    tk = load("results/timing_abba_kernel.json")
    if tk:
        a = tk["arms"]
        if "evento" in a and "ratio" in a["evento"]:
            check("§9e evento 比值", 0.895, a["evento"]["ratio"][0], 3e-3)
        if "eventq" in a and "ratio" in a["eventq"]:
            check("§9e eventq 比值", 0.776, a["eventq"]["ratio"][0], 3e-3)
            ok = a["eventq"]["ratio"][2] < 1.0
            (PASS if ok else FAIL).append("§9e 两次优化都未过 1")
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "§9e 两次优化都未过 1（eventq CI 上界 <1）", ok))

'''
assert anchor in s
s = s.replace(anchor, block + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
print("§9e checks added")
