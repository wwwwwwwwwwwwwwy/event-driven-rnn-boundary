import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
if "exact_rate" in s:
    print("already"); raise SystemExit
# EventFastRNN 增加 exact_rate 选项：精确 top-K 保证放电率，同时保留 torch.where（无 STE）
s = s.replace("""    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, eta=0.02):""",
              """    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, eta=0.02, exact_rate=False):""")
s = s.replace("""        self.f_target, self.eta = f_target, eta""",
              """        self.f_target, self.eta = f_target, eta
        self.exact_rate = exact_rate""")
s = s.replace("""            mask = u.abs() >= self.thr
            if self.training:""",
              """            if self.exact_rate:
                K = max(1, int(round(self.f_target * B * self.H)))
                flat = u.abs().flatten()
                self.thr = flat.kthvalue(flat.numel() - K + 1).values.detach()
            mask = u.abs() >= self.thr
            if self.training:""")
s = s.replace('''    if name.startswith("eventf"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventFastRNN(n_in, H, f_target=f, **kw), "event"''',
'''    if name.startswith("eventx"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventFastRNN(n_in, H, f_target=f, exact_rate=True, **kw), "event"
    if name.startswith("eventf"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventFastRNN(n_in, H, f_target=f, **kw), "event"''')
io.open(p,"w",encoding="utf-8").write(s)
print("EventFastRNN.exact_rate added")
