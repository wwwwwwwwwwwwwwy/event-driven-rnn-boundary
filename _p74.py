import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
old = '''            # STE：与 EventRNN 一致的替代梯度。去掉它精度会从 0.16 掉到 0.06（实测）。
            soft = torch.sigmoid((score - self.thr) / 0.1)'''
new = '''            mask = score >= self.thr
            # STE：与 EventRNN 一致的替代梯度。去掉它精度会从 0.16 掉到 0.06（实测）。
            soft = torch.sigmoid((score - self.thr) / 0.1)'''
assert old in s
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)
print("mask restored")
