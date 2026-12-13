import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "反回退" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # 反回退：已修掉的过时表述不许复活
    _txt = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
    for stale, why in (
            ("2×2 消融尚未完成", "§1c 完成后仍写「尚未完成」"),
            ("少数神经元被反复选中", "与 §4b 复测（100% 单元发过火）冲突"),
            ("它没有 §4b 的坍缩问题", "§4b 已撤稿，不能再引用")):
        ok = stale not in _txt
        (PASS if ok else FAIL).append("反回退：%s" % why)
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "反回退：" + why[:32], ok))

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("anti-regression checks added")
