import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace("            u = torch.where(mask, torch.zeros_like(u), u)",
              "            u = u * (1.0 - mask)")
io.open(p,"w",encoding="utf-8").write(s)
print("reset fixed (same as EventRNN)")
