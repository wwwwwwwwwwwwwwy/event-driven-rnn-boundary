import io, re
s = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
pat = re.compile(r".{0,22}§4[h-t].{0,26}")
seen = set()
for m in pat.finditer(s):
    t = m.group(0).replace("\n", " ")
    if t in seen:
        continue
    seen.add(t)
    print(t)
