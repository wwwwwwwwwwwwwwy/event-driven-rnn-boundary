import time, json, io, numpy as np, torch, models2, tasks2
torch.set_num_threads(10)
t = tasks2.get("mqar4"); B=64
res={}
for H in (1024, 4096):
    row={}
    for arch in ("dense","eventb@0.002","eventn@0.002","eventh@0.002"):
        torch.manual_seed(0)
        m,_ = models2.build(arch, t.n_in, H); m.train()
        rng=np.random.default_rng(0)
        xs=[t.make_batch(B,rng)[0] for _ in range(4)]
        for i in range(3): m(xs[i%4])
        t0=time.perf_counter()
        with torch.no_grad():
            for i in range(30): m(xs[i%4])
        row[arch]=round((time.perf_counter()-t0)/30*1000,2)
    res[str(H)]=row
    print(H, row)
json.dump(res, io.open("results/cost4.json","w",encoding="utf-8"), indent=1)
print("COST4_OK")
