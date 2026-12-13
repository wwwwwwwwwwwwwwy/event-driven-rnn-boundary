import io, re
s = io.open("BRAINALG_RESULTS.md", encoding="utf-8").read()
lines = s.splitlines()
cur = None
counts = []
for i, l in enumerate(lines):
    m = re.match(r"^(#{2,3}) (.+)$", l)
    if m:
        if cur: counts.append((cur[0], cur[1], i - cur[2]))
        cur = (m.group(1), m.group(2), i)
if cur: counts.append((cur[0], cur[1], len(lines) - cur[2]))
for lvl, title, n in counts:
    print("%-4s %-52s %4d 行" % (lvl, title[:50], n))
print("总行数 %d" % len(lines))
