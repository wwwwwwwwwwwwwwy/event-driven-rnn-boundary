import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
# 修 STE 软硬阈值不一致：软掩码必须用同一个 thr（top-K 分位数值），不能用从未赋值的 theta_i
old = """            soft = torch.sigmoid((u.abs() - thr) / self.tau)"""
assert old in s
# 已是旧版？检查 EventRNN 里那行
if "soft = torch.sigmoid((u.abs() - self.theta_i) / self.tau)" in s:
    s = s.replace("soft = torch.sigmoid((u.abs() - self.theta_i) / self.tau)",
                  "# 修 bug：软掩码必须用与硬掩码同一个 thr（原用的是从未赋值的 theta_i=0.5）\n            soft = torch.sigmoid((u.abs() - thr) / self.tau)")
    print("fixed STEs threshold mismatch")
else:
    print("already consistent")
# 删掉误导性的 theta_i buffer
s = s.replace('        self.register_buffer("theta_i", torch.full((H,), 0.5))\n', '')
io.open(p,"w",encoding="utf-8").write(s)
print("done")
