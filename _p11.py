import io
p="runner.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace('''ARCHS = ["dense", "gru", "lstm", "blockdiag", "diagssm", "attn", "hopfield", "delta",
         "event@0.05", "event@0.01", "event@0.002"]''',
'''ARCHS = ["dense", "gru", "lstm", "blockdiag", "diagssm", "attn", "hopfield", "delta",
         "event@0.05", "event@0.02", "event@0.01", "event@0.005", "event@0.002"]''')
io.open(p,"w",encoding="utf-8").write(s)
print("arch list expanded to 13")
