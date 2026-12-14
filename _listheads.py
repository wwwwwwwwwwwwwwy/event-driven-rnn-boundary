import io, re
s = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
h2 = re.findall(r"^## (\d+[a-z]?)\.", s, re.M)
h3 = re.findall(r"^### (\d+[a-z]?)\.", s, re.M)
print("## 级:", h2)
print("### 级:", h3)
print("总数:", len(h2) + len(h3))
