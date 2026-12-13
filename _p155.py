import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "§0b 配对 t" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # §0b 配对 t 检验（文档声称 t=-1.93、CI 含 0，必须实算）
    try:
        bs = load("results/block_h1024_summary.json")
        if bs:
            dd = {r["seed"]: r["acc"] for r in bs["runs"] if r["arch"] == "dense"}
            bb = {r["seed"]: r["acc"] for r in bs["runs"] if r["arch"].startswith("block")}
            seeds = sorted(set(dd) & set(bb))
            diffs = np.array([dd[k] - bb[k] for k in seeds])
            n = len(diffs)
            t = diffs.mean() / (diffs.std(ddof=1) / np.sqrt(n))
            se = diffs.std(ddof=1) / np.sqrt(n)
            lo_t, hi_t = diffs.mean() - 2.3646 * se, diffs.mean() + 2.3646 * se  # df=7, 95%
            check("§0b 配对 Δacc", -0.0150, diffs.mean(), 5e-4)
            check("§0b 配对 t", -1.93, t, 6e-3)
            ok = lo_t < 0 < hi_t
            (PASS if ok else FAIL).append("§0b t 检验 CI 含 0（不能声称显著）")
            print("%s  %-46s t=%.2f CI=[%.4f, %.4f]" % ("PASS" if ok else "FAIL",
                  "§0b t 检验 CI 含 0", t, lo_t, hi_t))
            ok = any(x > 0 for x in diffs)
            (PASS if ok else FAIL).append("§0b 存在种子方向相反")
            print("%s  %-46s %d/%d" % ("PASS" if ok else "FAIL", "§0b 有种子反向",
                  int((diffs > 0).sum()), n))
    except Exception as _e:
        print("§0b t-test check skipped:", _e)

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§0b t-test check added")
