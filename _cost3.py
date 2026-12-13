import time, numpy as np, torch, models2, tasks2
torch.set_num_threads(8)
t = tasks2.get("mqar4")
B = 64
print("%6s %-16s %10s" % ("H", "arm", "ms/step"))
for H in (1024, 4096):
    base = None
    for arch in ("dense", "eventb@0.002", "eventn@0.002", "eventh@0.002"):
        torch.manual_seed(0)
        m, _ = models2.build(arch, t.n_in, H)
        m.train()
        rng = np.random.default_rng(0)
        xs = [t.make_batch(B, rng)[0] for _ in range(4)]
        for i in range(3): m(xs[i % 4])
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(30): m(xs[i % 4])
        ms = (time.perf_counter() - t0) / 30 * 1000
        if base is None: base = ms
        print("%6d %-16s %10.2f  (%.2fx)" % (H, arch, ms, ms / base))
