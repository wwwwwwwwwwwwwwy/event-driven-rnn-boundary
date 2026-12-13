import io
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()
if "§0b" in s:
    print("already"); raise SystemExit
anchor = '''    # §2 B_eff：beff_fit'''
block = '''    # §0b 块级稀疏
    bs = load("results/block_h1024_summary.json")
    bt = load("results/timing_abba_block.json")
    if bs:
        pr = bs["paired"]
        check("§0b block acc", 0.327, pr["block_mean"], 2e-3)
        check("§0b dense acc", 0.312, pr["dense_mean"], 2e-3)
        check("§0b 配对 Δacc", -0.0150, pr["diff"], 3e-4)
        check("§0b CI 上界", -0.0005, pr["ci95"][1], 3e-4)
        ok = not pr["ci_crosses_0"] and pr["diff"] < 0
        (PASS if ok else FAIL).append("§0b 块级稀疏精度显著更高且 CI 不含 0")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
              "§0b block 精度显著更高 (CI 不含 0)", ok))
    if bt and "block8" in bt:
        r = bt["block8"]["ratio_vs_dense"]
        check("§0b block8 墙钟比", 1.088, r[0], 2e-3)
        check("§0b block8 CI 下界", 1.032, r[1], 2e-3)
        ok = r[1] > 1.0
        (PASS if ok else FAIL).append("§0b block8 墙钟显著更快 (CI >1)")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
              "§0b block8 墙钟显著更快 (CI 下界 >1)", ok))

'''
assert anchor in s
s = s.replace(anchor, block + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
print("verify_doc: §0b checks added")
