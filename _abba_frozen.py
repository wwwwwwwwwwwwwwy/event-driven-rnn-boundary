"""平稳口径：先用控制器热身收敛 z，然后冻结 z，再做 ABBA。

不冻结时比值不平稳（H=2048 逐块 1.09→0.76），因为训练中放电模式在变。
冻结后并集恒定，dense/event 才是同一个量。
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H = int(os.environ.get("H", "2048"))
SEED = int(os.environ.get("SEED", "0"))
N_BLOCKS = int(os.environ.get("N_BLOCKS", "8"))
STEPS = int(os.environ.get("STEPS_PER_BLOCK", "120"))
ARM = os.environ.get("EVENT_ARM", "eventn@0.002")
OUT = os.environ.get("OUT_JSON", "results/abba_frozen_%d.json" % H)
WARM = int(os.environ.get("WARM", "300"))
BATCH = 64

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
task = tasks2.get("mqar4")

def build(arch, lr, seed):
    torch.manual_seed(seed)
    m, _ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    return m, head, opt

def run(m, head, opt, rng, n):
    lossf = nn.CrossEntropyLoss()
    t0 = time.perf_counter()
    for _ in range(n):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
    return (time.perf_counter() - t0) / n * 1000

dense = build("dense", 1e-4, SEED)
ev = build(ARM, 5e-4, SEED)
rng = np.random.default_rng(1234 + SEED)

# 热身：让 z 收敛
run(ev[0], ev[1], ev[2], rng, WARM)
z0 = float(ev[0].z)
ev[0].eta = 0.0            # 冻结 z
u0 = ev[0].extra()["union_frac"]
print("warmup %d 步后 z=%.3f，冻结；并集 %.2f%%" % (WARM, z0, 100 * u0), flush=True)

for m, h, o in (dense, ev):
    run(m, h, o, rng, 20)

order = ["dense", "event"]
arms = {"dense": dense, "event": ev}
blocks = {"dense": [], "event": []}
for b in range(N_BLOCKS):
    for name in (order if b % 2 == 0 else order[::-1]):
        m, h, o = arms[name]
        blocks[name].append(run(m, h, o, rng, STEPS))
        print("[block %2d %-6s] %.2f ms" % (b, name, blocks[name][-1]), flush=True)

d, e = np.array(blocks["dense"]), np.array(blocks["event"])
ratio = d / e
r2 = np.random.default_rng(0)
bs = [ratio[r2.integers(0, len(ratio), len(ratio))].mean() for _ in range(10000)]
lo, hi = np.percentile(bs, [2.5, 97.5])
ex = ev[0].extra()
out = {"H": H, "arm": ARM, "seed": SEED, "z": z0, "warm": WARM,
       "union_frac": ex["union_frac"], "pair_rate": ex["pair_rate"],
       "dense_ms": [round(float(x), 2) for x in d],
       "event_ms": [round(float(x), 2) for x in e],
       "ratio_mean": round(float(ratio.mean()), 3),
       "ratio_ci": [round(float(lo), 3), round(float(hi), 3)],
       "per_block_ratio": [round(float(x), 3) for x in ratio],
       "acc_dense": None, "acc_event": None}
for name, (m, h, _) in arms.items():
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(128, np.random.default_rng(424242))
        oo = m(xe)
        lg = h(torch.stack([oo[t] for t in task.out_steps], 1))
        out["acc_" + name] = round(float((lg[:, 0].argmax(1) == ye[:, 0]).float().mean()), 4)
    m.train()
io.open(OUT, "w", encoding="utf-8").write(json.dumps(out, indent=1))
print("\ndense %.2f | event %.2f | ratio %.3f [%.3f, %.3f]"
      % (d.mean(), e.mean(), ratio.mean(), lo, hi))
print("并集 %.2f%%  acc dense %.3f / event %.3f"
      % (100 * ex["union_frac"], out["acc_dense"], out["acc_event"]))
print("FROZEN_OK")
