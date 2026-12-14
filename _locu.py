import io
s = io.open("models2.py", encoding="utf-8").read().splitlines()
i = next(k for k, l in enumerate(s) if "class EventTensorRNN" in l)
for k in range(i, i + 30):
    if "_u, self._p, self._s" in s[k]:
        print("%5d |%s|" % (k + 1, s[k]))
