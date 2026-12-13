import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "§1c 2x2" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # §1c 2x2 消融
    abl = load("results/ablation_ste_thr.json")
    if abl:
        def _c(ste, dt):
            return [r for r in abl if r["ste"] == ste and r["detach_thr"] == dt]
        for ste, dt, ea, eu in ((1, 0, 0.288, 9.9), (1, 1, 0.122, 3.7),
                                (0, 0, 0.160, 2.2), (0, 1, 0.160, 2.2)):
            rs = _c(ste, dt)
            if rs:
                check("§1c STE=%d dt=%d acc" % (ste, dt), ea, np.mean([r["acc"] for r in rs]), 2e-3)
                check("§1c STE=%d dt=%d 并集" % (ste, dt), eu, 100 * np.mean([r["union"] for r in rs]), 0.06)
        if _c(0, 0) and _c(0, 1):
            same = (abs(np.mean([r["acc"] for r in _c(0, 0)]) - np.mean([r["acc"] for r in _c(0, 1)])) < 1e-9
                    and abs(np.mean([r["union"] for r in _c(0, 0)]) - np.mean([r["union"] for r in _c(0, 1)])) < 1e-12)
            (PASS if same else FAIL).append("§1c 无 STE 时两格完全相同（阈值梯度无处可流）")
            print("%s  %-46s %s" % ("PASS" if same else "FAIL",
                                    "§1c 无 STE 时两格完全相同", same))
        if _c(1, 0) and _c(0, 0):
            ok = np.mean([r["acc"] for r in _c(1, 0)]) > np.mean([r["acc"] for r in _c(0, 0)])
            (PASS if ok else FAIL).append("§1c STE+阈值梯度 优于 硬掩码")
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§1c STE+阈值梯度优于硬掩码", ok))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§1c checks added")
