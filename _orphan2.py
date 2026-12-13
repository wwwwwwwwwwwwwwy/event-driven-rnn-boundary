import io, re
s = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
heads = re.findall(r"^### (\d+[a-z]?)\.", s, re.M)
refs = {}
for m in re.finditer(r"§(\d+[a-z]?)", s):
    refs[m.group(1)] = refs.get(m.group(1), 0) + 1
orph = [h for h in heads if refs.get(h, 0) == 0]
print("无人引用的小节:", orph if orph else "无（每节都有入口）")
