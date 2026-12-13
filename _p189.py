import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "acc_h2048" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # §4c 稠密在 H=2048 学得会（说明 H=4096 的失败是特例）
    a2 = load("results/acc_h2048.json")
    if a2:
        check("§4c 稠密 H=2048 acc", 0.301, a2[0]["acc"], 2e-3)
        ok = a2[0]["acc"] > 0.15
        (PASS if ok else FAIL).append("§4c 稠密在 H=2048 确实学会了")
        print("%s  %-46s %.3f" % ("PASS" if ok else "FAIL", "§4c 稠密 H=2048 学会", a2[0]["acc"]))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("H=2048 check added")
