import io
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()
if "§5 样本效率" in s: print("already"); raise SystemExit
anchor = '''    # §6 参数表'''
block = '''    # §5 样本效率轴（eventx 的 acc-vs-并集）
    pau = load("results/pareto_acc_union.json")
    if pau:
        ex = {f: [r for r in pau if r["arch"] == "eventx@%g" % f] for f in (0.002, 0.005, 0.01)}
        for f, exp_a, exp_u in ((0.002, 0.160, 2.15), (0.005, 0.135, 3.32), (0.01, 0.138, 5.20)):
            if ex[f]:
                check("§5 eventx@%g acc" % f, exp_a, np.mean([r["acc"] for r in ex[f]]), 3e-3)
                check("§5 eventx@%g 并集" % f, exp_u, 100 * np.mean([r["union"] for r in ex[f]]), 0.05)
        if ex[0.002] and ex[0.01]:
            a0 = np.mean([r["acc"] for r in ex[0.002]]); a1 = np.mean([r["acc"] for r in ex[0.01]])
            u0 = np.mean([r["union"] for r in ex[0.002]]); u1 = np.mean([r["union"] for r in ex[0.01]])
            ok = (u1 / u0 > 2.0) and (a1 < a0)
            (PASS if ok else FAIL).append("§5 并集翻倍但精度未上升")
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "§5 并集 %.2f× 而精度下降（瓶颈不是稀疏度）" % (u1 / u0), ok))

'''
assert anchor in s
s = s.replace(anchor, block + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
print("§5 checks added")
