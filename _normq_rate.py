"""第一关：放电率能不能被这个无量纲控制器稳住（不排序版）。"""
import io, json
import numpy as np, torch
import models2, tasks2

torch.set_num_threads(2)
task = tasks2.get("mqar4")
res = []
print("%-8s %8s %10s %10s %8s" % ("f", "实测率", "并集", "z", "步数"))
for f in (0.002, 0.005, 0.01):
    torch.manual_seed(0)
    m = models2.EventNormRNN(task.n_in, 512, f_target=f)
    m.train()
    rng = np.random.default_rng(0)
    rates = []
    for step in range(300):
        xb, _ = task.make_batch(32, rng)
        m(xb)
        rates.append(m.last_pair)
    tail = float(np.mean(m._p)) if m._p else 0.0
    # 取最后 50 步的实际率：用 forward 内部累计的 _p 已被清空，改用最后一批的 last_pair
    ex = m.extra()
    res.append({"f": f, "z": float(m.z), **ex})
    print("%-8g %8.3f%% %9.2f%% %8.3f %8d"
          % (f, 100 * ex["pair_rate"], 100 * ex["union_frac"], float(m.z), 300))

json.dump(res, io.open("results/normq_rate.json", "w", encoding="utf-8"), indent=1)
print("\n目标 / 实测：")
for r in res:
    print("  f=%-6g 目标 %.2f%%  实测 %.3f%%  偏差 %+.0f%%"
          % (r["f"], 100 * r["f"], 100 * r["pair_rate"],
             100 * (r["pair_rate"] / r["f"] - 1)))
print("RATE_OK")
