import io
p = "models2.py"; s = io.open(p, encoding="utf-8").read()

# 找到 EventOptRNN 段和 EventBalRNN 段
def seg(name):
    i = s.find("class %s" % name)
    j = s.find("\nclass ", i + 10)
    return (i, j if j > 0 else len(s))

# 1) 从 EventOptRNN 删掉误插的行
i, j = seg("EventOptRNN")
body = s[i:j]
bad = "            self.ever |= hot\n"
assert bad in body
body = body.replace(bad, "", 1)
s = s[:i] + body + s[j:]

# 2) 插进 EventBalRNN：紧跟它自己的 _u.append 之后
i, j = seg("EventBalRNN")
body = s[i:j]
anchor = "                self._u.append(int(idx.numel()))\n"
assert body.count(anchor) == 1, body.count(anchor)
body = body.replace(anchor, anchor + "            self.ever |= hot\n", 1)
assert "self.ever |= hot" in body
s = s[:i] + body + s[j:]

io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("ever-update moved into EventBalRNN, removed from EventOptRNN")
