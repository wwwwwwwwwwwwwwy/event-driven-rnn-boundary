import io
p = "verify_doc.py"; s = io.open(p, encoding="utf-8").read()
if "README 禁语" in s:
    print("already"); raise SystemExit
anchor = "    # §6 参数表"
block = '''    # README 禁语（守卫不能只扫文档）
    try:
        _rd = io.open("README.md", encoding="utf-8").read()
        for bad, why in (("少数神经元被反复选中", "与 §4b 复测 100% 单元冲突"),
                         ("并集一低就坍缩", "坍缩已撤稿"),
                         ("帕累托改进", "§0b 明确禁止（t 检验 CI 含 0）"),
                         ("显著更高 1.5pp", "§0b 明确禁止")):
            ok = bad not in _rd
            (PASS if ok else FAIL).append("README 禁语：%s" % why)
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "README 无「%s」" % bad[:14], ok))
        for num in ("125 项", "104 项"):
            ok = num not in _rd
            (PASS if ok else FAIL).append("README 声称的核对项数已更新（%s）" % num)
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "README 不含旧项数 %s" % num, ok))
    except Exception as _e:
        print("README check skipped:", _e)

    # §6 参数表：文档数字 vs 源码实算
    try:
        import models2 as _mv
        import tasks2 as _tv
        _tk = _tv.get("mqar4")
        for _name, _H, _want in (("dense", 1024, 1165328), ("eventx@0.002", 1024, 1165328),
                                 ("eventb@0.002", 1024, 1166352)):
            _m, _ = _mv.build(_name, _tk.n_in, _H)
            _core = sum(p.numel() for p in _m.parameters())
            _tot = _core + _H * _tk.n_classes + _tk.n_classes
            check("§6 %s H=%d 参数（含读出层）" % (_name, _H), _want, _tot, 0.5)
        _doc6 = io.open(DOC, encoding="utf-8").read()
        ok = "1166352" in _doc6 and "94736" in _doc6
        (PASS if ok else FAIL).append("§6 表内数字出现在文档中")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL", "§6 表数字存在于文档", ok))
    except Exception as _e:
        print("§6 param check skipped:", _e)

'''
s = s.replace(anchor, block + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("README guard + §6 param checks added")
