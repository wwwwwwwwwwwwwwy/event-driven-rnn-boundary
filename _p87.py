import io, re
for p in ("timing_abba.py", "_abba_b.py"):
    s = io.open(p, encoding="utf-8").read()
    i = s.find('    print("  → %s"')
    if i < 0:
        print("%s: not found" % p); continue
    j = s.find("\n", s.find(")))", i))
    stmt = s[i:j]
    new = ('    verdict = ("CI 含 1：差值不显著" if lo <= 1 <= hi\n'
           '               else ("CI 不含 1 且比值 > 1：event 更快"\n'
           '                     if lo > 1 else\n'
           '                     "CI 不含 1 且比值 < 1：event 更慢（负结果）"))\n'
           '    print("  → %s" % verdict)')
    s = s[:i] + new + s[j:]
    io.open(p, "w", encoding="utf-8").write(s)
    print("%s: replaced:\n%s\n---" % (p, stmt))
