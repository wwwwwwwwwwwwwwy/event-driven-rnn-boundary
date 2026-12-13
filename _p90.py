import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "§5e 墙钟" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
assert anchor in s
block = '''    # §5e 墙钟与选择成本分解
    tb = load("results/timing_abba_eventb.json")
    sc = load("results/selection_cost.json")
    if tb:
        check("§5e 并集", 8.66, 100 * tb["union_frac"], 1e-2)
        check("§5e ratio dense/event", 0.719, tb["ratio_mean"], 1e-3)
        check("§5e dense ms", 59.09, np.mean(tb["dense_ms"]), 0.01)
        check("§5e event ms", 82.16, np.mean(tb["event_ms"]), 0.01)
        ok = (tb["ratio_ci"][1] < 1.0)
        (PASS if ok else FAIL).append("§5e 墙钟为负且 CI 不含 1")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§5e 墙钟 CI 上界 < 1", tb["ratio_ci"][1]))
        ok = all(x < 1.0 for x in tb["per_block_ratio"])
        (PASS if ok else FAIL).append("§5e 8 块全部 < 1")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§5e 逐块比值全 < 1", len(tb["per_block_ratio"])))
    if sc:
        check("§5e 稠密前向 ms", 13.96, sc["dense"], 0.01)
        check("§5e 事件前向（无选择）ms", 18.52, sc["eventb_nosel"], 0.01)
        check("§5e 事件前向（完整）ms", 31.32, sc["eventb_full"], 0.01)
        check("§5e 选择成本 ms", 12.80, sc["eventb_full"] - sc["eventb_nosel"], 0.02)
        ok = sc["eventb_nosel"] > sc["dense"]
        (PASS if ok else FAIL).append("§5e 零选择成本仍慢于稠密")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§5e 零选择成本仍慢于稠密",
                                round(sc["eventb_nosel"] / sc["dense"], 2)))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§5e checks added")
