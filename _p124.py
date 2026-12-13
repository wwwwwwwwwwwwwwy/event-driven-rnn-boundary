import io, re
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
n = 0
# 只修 4c 区块里的字面 %%
i = s.find("    # ---- 4c 宽度外推（放在 4b 之后")
j = s.find("    # ---- 5 ")
body = s[i:j]
pairs = [
 ('并集约 8%% 的 `eventb` 再往上测', '并集约 8% 的 `eventb` 再往上测'),
 ('| H | 并集 | dense ms | event ms | dense/event | 95%% CI |', '| H | 并集 | dense ms | event ms | dense/event | 95% CI |'),
 ('并集约 8%% 随宽度基本不变', '并集约 8% 随宽度基本不变'),
 ('H=1024 是 8.66%%、H=2048 是 8.08%%', 'H=1024 是 8.66%、H=2048 是 8.08%'),
]
for a, b in pairs:
    if a in body:
        body = body.replace(a, b); n += 1
s = s[:i] + body + s[j:]
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("fixed", n, "literal %% inside 4c")
