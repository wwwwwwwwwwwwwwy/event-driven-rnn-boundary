import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "§0 行内自洽" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # §0 墙钟表必须行内自洽（禁止跨行拼接 dense 与 event）
    ab0 = load("results/timing_abba.json")
    tb0 = load("results/timing_abba_eventb.json")
    if ab0:
        r_in = ab0["dense_mean"] / ab0["event_mean"]
        check("§0 eventx 行内比值自洽", ab0["ratio_mean"], r_in, 2e-3)
    if tb0:
        r_in = np.mean(tb0["dense_ms"]) / np.mean(tb0["event_ms"])
        check("§0 eventb 行内比值自洽", tb0["ratio_mean"], r_in, 2e-3)
        ok = abs(tb0["ratio_mean"] - np.mean(tb0["dense_ms"]) / np.mean(tb0["event_ms"])) < 5e-3
        (PASS if ok else FAIL).append("§0 eventb 行未跨次拼接")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§0 eventb 行未跨次拼接", ok))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§0 row-consistency checks added")
