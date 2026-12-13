import io, re
s = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
heads = set(re.findall(r"^#{2,3} (\d+[a-z]?)\.", s, re.M))
# 章节号也来自 "## 4." 这种
heads |= set(re.findall(r"^## (\d+)\.", s, re.M))
refs = set()
for m in re.finditer(r"§(\d+[a-z]?)", s):
    refs.add(m.group(1))
missing = sorted(r for r in refs if r not in heads)
print("标题里的编号:", sorted(heads))
print("正文引用:", sorted(refs))
print("悬空引用:", missing)
