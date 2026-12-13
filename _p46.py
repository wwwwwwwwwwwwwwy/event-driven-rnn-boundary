import io
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()
if "§2 实测并集" in s: print("already"); raise SystemExit
anchor = '''    # §3 微基准：micro_event'''
block = '''    # §2 实测并集（verifier 指出过跨源拼接，这里锁死 5 个点）
    um = load("results/union_measured.json")
    if um:
        ex = {round(r["pair"], 6): r for r in um if r["kind"] == "eventx"}
        for p_, u_ in ((0.0005, 2.52), (0.002, 9.13), (0.005, 19.03), (0.01, 32.19), (0.05, 76.88)):
            k = min(ex, key=lambda x: abs(x - p_))
            check("§2 实测并集 p=%.3f%%" % (100 * p_), u_, 100 * ex[k]["union"], 0.05)
        ctl = [r for r in um if r["kind"] == "eventf"]
        if ctl:
            check("§2 控制器配置数", 4, len(ctl), 0)
            check("§2 控制器最低放电率", 1.96, 100 * min(r["pair"] for r in ctl), 0.02)

'''
assert anchor in s
s = s.replace(anchor, block + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
print("§2 checks added")
