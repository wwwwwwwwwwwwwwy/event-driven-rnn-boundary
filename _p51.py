import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace("def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, refresh=10):",
              "def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, refresh=1):")
io.open(p,"w",encoding="utf-8").write(s)
print("refresh default = 1")
