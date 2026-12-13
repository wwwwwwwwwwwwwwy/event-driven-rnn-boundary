"""一步的耗时拆分（修正版 v2）。

上一版有个致命错误：full_step() 用的是**预生成缓存**的 batch，不含 make_batch，
却在报告里减掉了 make_batch，导致「反向+优化器」被低估 10 ms。

正确口径：
  * step_cached  = 前向 + 反向 + 优化器（不含数据生成）
  * make_batch   = 单独量
  * step_fresh   = 含数据生成的完整一步
  backward+opt   = step_cached - forward
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, BATCH, N = 1024, 64, 30
torch.set_num_threads(int(os.environ.get("THREADS", "6")))
task = tasks2.get("mqar4")
torch.manual_seed(0)
m, _ = models2.build("dense", task.n_in, H)
head = nn.Linear(H, task.n_classes)
opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=1e-4)
lossf = nn.CrossEntropyLoss()
rng = np.random.default_rng(1234)

def timeit(fn, n=N, warm=5):
    for _ in range(warm):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000

CACHE = [task.make_batch(BATCH, np.random.default_rng(i)) for i in range(20)]
k = [0]
def nb():
    b = CACHE[k[0] % len(CACHE)]; k[0] += 1
    return b

def fwd_only():
    xb, _ = nb()
    with torch.no_grad():
        o = m(xb)
        return head(torch.stack([o[t] for t in task.out_steps], 1))

def step_cached():
    xb, yb = nb()
    opt.zero_grad(set_to_none=True)
    o = m(xb)
    lg = head(torch.stack([o[t] for t in task.out_steps], 1))
    lossf(lg[:, 0], yb[:, 0]).backward()
    torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
    opt.step()

def step_fresh():
    xb, yb = task.make_batch(BATCH, rng)
    opt.zero_grad(set_to_none=True)
    o = m(xb)
    lg = head(torch.stack([o[t] for t in task.out_steps], 1))
    lossf(lg[:, 0], yb[:, 0]).backward()
    torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
    opt.step()

def gen_only():
    task.make_batch(BATCH, rng)

res = {}
res["make_batch_ms"] = round(timeit(gen_only), 2)
res["forward_ms"] = round(timeit(fwd_only), 2)
res["step_cached_ms"] = round(timeit(step_cached), 2)
res["step_fresh_ms"] = round(timeit(step_fresh), 2)
res["backward_plus_opt_ms"] = round(res["step_cached_ms"] - res["forward_ms"], 2)
res["forward_share"] = round(res["forward_ms"] / res["step_cached_ms"], 4)
res["backward_share"] = round(res["backward_plus_opt_ms"] / res["step_cached_ms"], 4)
res["gen_share_of_fresh"] = round(res["make_batch_ms"] / res["step_fresh_ms"], 4)
res["protocol"] = ("H=%d, batch=%d, %d iters, threads=%s；step_cached 不含数据生成，"
                   "step_fresh 含" % (H, BATCH, N, os.environ.get("THREADS", "6")))
io.open("results/profile_step_clean.json", "w", encoding="utf-8").write(json.dumps(res, indent=1))
for k2, v in res.items():
    print("%-24s %s" % (k2, v))
print("PROFILE_V2_OK")
