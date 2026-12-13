import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
old = '''    if ab0:
        r_in = ab0["dense_mean"] / ab0["event_mean"]
        check("§0 eventx 行内比值自洽", ab0["ratio_mean"], r_in, 2e-3)
    if tb0:
        r_in = np.mean(tb0["dense_ms"]) / np.mean(tb0["event_ms"])
        check("§0 eventb 行内比值自洽", tb0["ratio_mean"], r_in, 2e-3)
        ok = abs(tb0["ratio_mean"] - np.mean(tb0["dense_ms"]) / np.mean(tb0["event_ms"])) < 5e-3'''
new = '''    if ab0:
        # ratio_mean 是「逐块比值的均值」，不是「均值的比」
        r_in = float(np.mean(np.array(ab0["dense_ms"]) / np.array(ab0["event_ms"])))
        check("§0 eventx 行内比值自洽（逐块商均值）", ab0["ratio_mean"], r_in, 5e-4)
    if tb0:
        r_in = float(np.mean(np.array(tb0["dense_ms"]) / np.array(tb0["event_ms"])))
        check("§0 eventb 行内比值自洽（逐块商均值）", tb0["ratio_mean"], r_in, 5e-4)
        ok = abs(tb0["ratio_mean"] - r_in) < 5e-4'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("check corrected to per-block mean of ratios")
