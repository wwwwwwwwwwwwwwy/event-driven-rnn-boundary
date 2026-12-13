import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
old = '''        ex = [r for r in um if r["kind"] == "eventx"]
        L += ["精确 top-K（放电率可控）的实测：", "",
              "| 每对放电率 p | 实测并集 |", "|---|---|"]
        for r in ex:
            L.append("| %.3f%% | %.2f%% |" % (100 * r["pair"], 100 * r["union"]))
        L.append("")
        ctl'''
new = '''        ex = [r for r in um if r["kind"] == "eventx"]
        L += ["精确 top-K 的放电率可控（%.3f%%~%.1f%%，正好命中目标）；"
              "逐点实测值见下面的 B_eff 表。" % (100 * ex[0]["pair"], 100 * ex[-1]["pair"]), ""]
        ctl'''
assert old in s
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("removed duplicate table")
