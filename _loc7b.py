import io
s = io.open("gen_results.py", encoding="utf-8").read().splitlines()
for i, l in enumerate(s):
    if "发明新架构" in l:
        for k in range(max(0, i - 8), min(len(s), i + 3)):
            print("%5d |%s|" % (k + 1, s[k]))
        break
