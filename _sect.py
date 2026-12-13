import io
s=io.open("BRAINALG_RESULTS.md",encoding="utf-8").read()
for l in s.splitlines():
    if l.startswith("## ") or l.startswith("### "): print(l)
print("bytes:", len(s.encode("utf-8")))
