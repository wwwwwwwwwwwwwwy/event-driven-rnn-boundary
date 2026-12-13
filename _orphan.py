import io, re
s = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
heads = re.findall(r"^### (\d+[a-z]?)\.", s, re.M)
refs = {}
for m in re.finditer(r"§(\d+[a-z]?)", s):
    refs[m.group(1)] = refs.get(m.group(1), 0) + 1
for h in heads:
    n = refs.get(h, 0)
    flag = "" if n > 0 else "   ← 无人引用"
    print("  §%-3s 被引用 %2d 次%s" % (h, n, flag))
