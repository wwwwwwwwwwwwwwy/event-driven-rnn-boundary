import io, inspect, re, models2
print("models2.__file__ =", models2.__file__)
src = io.open("models2.py", encoding="utf-8").read()
# 找 ever 那行属于哪个类
idx = src.find("self.ever |= hot")
head = src[:idx]
cls = re.findall(r"\nclass (\w+)", head)[-1]
print("那行属于类:", cls, "| 行号:", src[:idx].count("\n") + 1)
i2 = src.find("self.ever = ", 0)
print("reset_ever 定义存在:", "def reset_ever" in src)
s_bal = inspect.getsource(models2.EventBalRNN.forward)
print("EventBalRNN.forward 含 ever:", "ever" in s_bal)
print("EventBalRNN.forward 最后 6 行:")
print("\n".join(s_bal.splitlines()[-6:]))
