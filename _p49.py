import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace('"### 9b. 天花板计算：即使把排序完全免费，也翻不过来"',
              '"### 9b. 当前实现的上限：即使排序免费也只有 0.880"')
io.open(p,"w",encoding="utf-8").write(s)

v="verify_doc.py"; t=io.open(v,encoding="utf-8").read()
if "§9c" not in t:
    anchor = '''    # §6 参数表'''
    block = '''    # §9c 与实现无关的上界
    ce = load("results/ceiling_impl_independent.json")
    if ce:
        check("§9c 稠密完整一步", 42.80, ce["dense_full_ms"], 0.05)
        check("§9c 纯前向", 13.88, ce["dense_forward_ms"], 0.05)
        check("§9c 反向占比", 0.676, ce["backward_share"], 3e-3)
        check("§9c 并集9%上限", 1.419, ce["ceilings"]["0.09"], 3e-3)
        check("§9c 并集1%上限", 1.473, ce["ceilings"]["0.01"], 3e-3)
        ok = ce["ceilings"]["0.01"] > 1.0
        (PASS if ok else FAIL).append("§9c 架构上限 >1（与实现无关）")
        print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
              "§9c 架构上限 1.47 >1（与当前实现无关）", ok))

'''
    t = t.replace(anchor, block + anchor, 1)
    io.open(v,"w",encoding="utf-8").write(t)
print("9b retitled + 9c checks")
