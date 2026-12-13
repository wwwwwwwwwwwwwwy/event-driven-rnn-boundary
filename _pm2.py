import torch, models2, tasks2
t = tasks2.get("mqar4")
for H in (256, 512, 1024):
    row=[]
    for a in ("dense","event@0.002","eventf@0.002"):
        m,_ = models2.build(a, t.n_in, H)
        p = sum(x.numel() for x in m.parameters())
        row.append("%s=%d" % (a,p))
    print("H=%4d  " % H + "  ".join(row))
