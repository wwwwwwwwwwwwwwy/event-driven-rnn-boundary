import io
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()
if "§9f" in s: print("already"); raise SystemExit
anchor = '''    # §6 参数表'''
block = '''    # §9f 三条路径汇总
    tf = load("results/timing_abba_fused.json")
    tk2 = load("results/timing_abba_kernel.json")
    if tf:
        if "evento" in tf["arms"] and "ratio" in tf["arms"]["evento"]:
            check("§9f evento 比值（本次）", 0.938, tf["arms"]["evento"]["ratio"][0], 3e-3)
        if "eventg" in tf["arms"] and "ratio" in tf["arms"]["eventg"]:
            check("§9f eventg 比值", 0.855, tf["arms"]["eventg"]["ratio"][0], 3e-3)
        allbelow = True
        for src in (tf, tk2):
            if not src: continue
            for nm in ("evento", "eventg", "eventq"):
                if nm in src["arms"] and "ratio" in src["arms"][nm]:
                    if src["arms"][nm]["ratio"][0] >= 1.0:
                        allbelow = False
        (PASS if allbelow else FAIL).append("§9f 三条优化路径的比值全部 <1")
        print("%s  %-46s %s" % ("PASS" if allbelow else "FAIL",
              "§9f 三条优化路径全部 <1（无一翻盘）", allbelow))

'''
assert anchor in s
s = s.replace(anchor, block + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
print("§9f checks added")
