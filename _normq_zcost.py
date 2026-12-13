"""为什么并集降了反而更慢？固定 z 测前向耗时与「火的列数 / 分散度」。"""
import io, json, os, time
import numpy as np, torch
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "8")))
B = 64
task = tasks2.get("mqar4")

res = []
for H in (1024, 4096):
    torch.manual_seed(0)
    m = models2.EventNormRNN(task.n_in, H, f_target=0.002)
    m.train()
    rng = np.random.default_rng(0)
    xs = [task.make_batch(B, rng)[0] for _ in range(4)]
    # 先跑 60 步让它进入稳态
    for i in range(60):
        m(xs[i % 4])
    for z in (2.0, 4.0, 6.0, 8.0):
        m.z.fill_(z)
        m.eta = 0.0           # 冻结 z
        for i in range(3):
            m(xs[i % 4])
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(20):
                m(xs[i % 4])
        ms = (time.perf_counter() - t0) / 20 * 1000
        ex = m.extra()
        # 分散度：活跃列在 [0,H) 上的平均跨度（最大列号-最小列号）/H 不可得，改用并集/事件数比
        row = {"H": H, "z": z, "ms": round(ms, 2),
               "union": round(float(ex["union_frac"]), 4),
               "pair": round(float(ex["pair_rate"]), 5)}
        res.append(row)
        print("H=%-5d z=%.1f  ms=%7.2f  并集 %5.2f%%  率 %.3f%%"
              % (H, z, ms, 100 * ex["union_frac"], 100 * ex["pair_rate"]))

json.dump(res, io.open("results/normq_zcost.json", "w", encoding="utf-8"), indent=1)
print("ZCOST_OK")
