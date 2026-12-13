import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "§5d" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
assert anchor in s
block = '''    # §5d 四格对照
    fa = load("results/final_acc_union.json")
    bf = load("results/bias_frozen.json")
    doc_txt = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
    if fa:
        def _cell(arch, lam):
            rs = [r for r in fa if r["arch"] == arch and abs(r["lam"] - lam) < 1e-9]
            return rs
        for arch, lam, ea, eu in (("eventx@0.002", 0.0, 0.160, 2.2),
                                  ("eventb@0.002", 0.0, 0.280, 9.6),
                                  ("eventb@0.002", 1.0, 0.294, 9.6)):
            rs = _cell(arch, lam)
            if rs:
                check("§5d %s λ=%g acc" % (arch, lam), ea, np.mean([r["acc"] for r in rs]), 2e-3)
                check("§5d %s λ=%g 并集" % (arch, lam), eu, 100 * np.mean([r["union"] for r in rs]), 0.06)
    if bf:
        check("§5d bias 冻结 acc", 0.280, np.mean([r["acc"] for r in bf]), 2e-3)
        check("§5d bias 冻结 并集", 9.9, 100 * np.mean([r["union"] for r in bf]), 0.2)
    # 撤回的那条错误结论不许回来
    stale = "必须配替代梯度"
    ok = stale not in doc_txt
    (PASS if ok else FAIL).append("§1b 已撤回的错误结论不在文档里")
    print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§1b 撤回的 STE 结论未复活", ok))
    has_err = "已撤回" in doc_txt and "勘误" in doc_txt
    (PASS if has_err else FAIL).append("§1b 勘误段存在")
    print("%s  %-46s %s" % ("PASS" if has_err else "FAIL", "§1b 勘误段存在", has_err))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§5d checks added")
