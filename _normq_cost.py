"""第二关：选择成本到底降了多少（前向，无梯度）。"""
import io, json, os, time
import numpy as np, torch
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "8")))
task = tasks2.get("mqar4")
B, T = 64, 11
STEPS = 40

def bench(m, rng, n=STEPS):
    xs = [task.make_batch(B, rng)[0] for _ in range(4)]
    for i in range(3):
        m(xs[i % 4])
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(n):
            m(xs[i % 4])
    return (time.perf_counter() - t0) / n * 1000

res = {}
print("%6s %-14s %10s %8s" % ("H", "arm", "ms/step", "相对 dense"))
for H in (1024, 4096):
    row = {}
    for name, make in (("dense", lambda H=H: models2.DenseRNN(task.n_in, H)),
                       ("eventb(排序)", lambda H=H: models2.EventBalRNN(task.n_in, H, f_target=0.002, learnable_bias=False)),
                       ("eventn(均值+std)", lambda H=H: models2.EventNormRNN(task.n_in, H, f_target=0.002))):
        torch.manual_seed(0)
        m = make()
        m.train()
        ms = bench(m, np.random.default_rng(0))
        row[name] = round(ms, 2)
        print("%6d %-14s %10.2f %8.2f" % (H, name, ms, ms / row.get("dense", ms)))
    res[str(H)] = row

json.dump(res, io.open("results/normq_cost.json", "w", encoding="utf-8"), indent=1)
print("\n选择成本（相对同宽度 dense）：")
for H in ("1024", "4096"):
    r = res[H]
    print("  H=%s  排序版 %.2f×  →  无排序版 %.2f×" % (H, r["eventb(排序)"] / r["dense"], r["eventn(均值+std)"] / r["dense"]))
print("COST_OK")
