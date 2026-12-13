import io
for p in ("timing_abba.py", "_abba_b.py"):
    s = io.open(p, encoding="utf-8").read()
    old = 'print("  → %s" % ("CI 含 1：墙钟优势不成立" if lo <= 1 <= hi else "CI 不含 1：墙钟优势成立"))'
    new = ('print("  → %s" % ("CI 含 1：差值不显著"\n'
           '                       else ("CI 不含 1 且比值 > 1：event 更快"\n'
           '                             if lo > 1 else\n'
           '                             "CI 不含 1 且比值 < 1：event 更慢（负结果）")))')
    if old in s:
        s = s.replace(old, new)
        io.open(p, "w", encoding="utf-8").write(s)
        print("%s: verdict message fixed" % p)
    else:
        print("%s: anchor not found" % p)
