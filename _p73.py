import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
old = '''            mask = score >= self.thr
            h = torch.where(mask, torch.tanh(u), h * self.decay)
            u = torch.where(mask, torch.zeros_like(u), u)'''
new = '''            # STE：与 EventRNN 一致的替代梯度。去掉它精度会从 0.16 掉到 0.06（实测）。
            soft = torch.sigmoid((score - self.thr) / 0.1)
            m = soft - soft.detach() + mask.to(soft.dtype)
            h = h * self.decay * (1.0 - m) + m * torch.tanh(u)
            u = torch.where(mask, torch.zeros_like(u), u)'''
assert old in s
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)
print("STE restored in EventBalRNN")
