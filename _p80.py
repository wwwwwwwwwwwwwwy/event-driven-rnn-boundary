import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
# EventFastRNN 里的 mask 是 bool，恢复成 where
s = s.replace("            h = torch.where(mask, torch.tanh(u), h * self.decay)\n            u = u * (1.0 - mask)",
              "            h = torch.where(mask, torch.tanh(u), h * self.decay)\n            u = torch.where(mask, torch.zeros_like(u), u)")
io.open(p,"w",encoding="utf-8").write(s)
print("EventFastRNN reset restored")
