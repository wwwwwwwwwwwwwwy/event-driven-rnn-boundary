import io
s = io.open("gen_results.py", encoding="utf-8").read().splitlines()
for i, l in enumerate(s):
    if "低线程数下 eventt 不吃亏" in l:
        for k in range(i, min(i + 6, len(s))):
            print("%4d |%s|" % (k + 1, s[k]))
        break
