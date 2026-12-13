import io
p="calib.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace("for f in (0.05, 0.01, 0.002):", "for f in (0.02, 0.01, 0.005, 0.002):")
io.open(p,"w",encoding="utf-8").write(s)
print("calib f sweep updated")
