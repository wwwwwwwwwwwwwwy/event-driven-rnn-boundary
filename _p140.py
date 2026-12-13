import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "§4c H=4096" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # §4c 宽度外推
    h2 = load("results/timing_abba_eventb_h2048.json")
    h4 = load("results/timing_abba_eventb_h4096.json")
    h4b = load("results/timing_abba_eventb_h4096_seed1.json")
    if h2:
        check("§4c H=2048 ratio", 0.924, h2["ratio_mean"], 1e-3)
        check("§4c H=2048 并集", 8.08, 100 * h2["union_frac"], 0.01)
    if h4:
        check("§4c H=4096 ratio", 1.075, h4["ratio_mean"], 1e-3)
        check("§4c H=4096 并集", 8.33, 100 * h4["union_frac"], 0.01)
        check("§4c H=4096 dense ms", 411.95, np.mean(h4["dense_ms"]), 0.01)
        check("§4c H=4096 event ms", 383.21, np.mean(h4["event_ms"]), 0.01)
        ok = h4["ratio_ci"][0] > 1.0
        (PASS if ok else FAIL).append("§4c H=4096 CI 下界 > 1（事件臂更快）")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§4c H=4096 CI 下界 > 1", h4["ratio_ci"][0]))
        ok = all(x > 1.0 for x in h4["per_block_ratio"])
        (PASS if ok else FAIL).append("§4c H=4096 全部分块 > 1")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§4c H=4096 分块全 > 1", len(h4["per_block_ratio"])))
    if h4b:
        ok = h4b["ratio_mean"] > 1.0
        (PASS if ok else FAIL).append("§4c H=4096 复核（seed 1）仍 > 1")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§4c H=4096 复核仍 > 1", h4b["ratio_mean"]))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§4c checks added")
