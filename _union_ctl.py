"""控制并集 vs 控制放电率：谁能让成本稳定，精度掉多少？

对照组 eventt（控制 pair_rate，f=0.002）；实验组 EventUnionRNN（控制 union=6%）。
记每步的 union 与 pair_rate，算 900 步内的块间 CV。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, models_union, tasks2

H, STEPS, LR, BATCH = 1024, 900, 5e-4, 64
SEEDS = int(os.environ.get("SEEDS", "3"))
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
torch.set_flush_denormal(True)
task = tasks2.get("mqar4")
lossf = nn.CrossEntropyLoss()
PATH = "results/union_ctl.json"


def run(kind, seed):
    torch.manual_seed(seed)
    if kind == "eventt":
        m, _ = models2.build("eventt@0.002", task.n_in, H, record=True)
    else:
        m = models_union.EventUnionRNN(task.n_in, H, u_target=0.06, eta=0.5)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=LR)
    rng = np.random.default_rng(7 + seed)
    us, ps = [], []
    for _ in range(STEPS):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        ex = m.extra()
        us.append(float(ex["union_frac"]))
        ps.append(float(ex["pair_rate"]))
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    u = np.array(us[100:])
    p = np.array(ps[100:])
    # 块间 CV：每 100 步一块
    nb = len(u) // 100
    ublk = np.array([u[i * 100:(i + 1) * 100].mean() for i in range(nb)])
    pblk = np.array([p[i * 100:(i + 1) * 100].mean() for i in range(nb)])
    return {"kind": kind, "seed": seed, "acc": round(acc, 4),
            "union_mean": round(float(u.mean()), 4),
            "union_block_cv": round(float(ublk.std(ddof=1) / ublk.mean()), 4),
            "pair_mean": round(float(p.mean()), 5),
            "pair_block_cv": round(float(pblk.std(ddof=1) / pblk.mean()), 4)}


out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
out = [r for r in out if not (r["kind"] == "eventt" and r["union_mean"] >= 0.999)]  # 丢掉无效对照
have = {(r["kind"], r["seed"]) for r in out}
for kind in ("eventt", "union"):
    for seed in range(SEEDS):
        if (kind, seed) in have:
            continue
        r = run(kind, seed)
        out.append(r)
        io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
        print("  %-6s seed%d  acc %.3f  union %.2f%% (blk CV %.1f%%)  pair %.3f%% (blk CV %.1f%%)"
              % (kind, seed, r["acc"], 100 * r["union_mean"], 100 * r["union_block_cv"],
                 100 * r["pair_mean"], 100 * r["pair_block_cv"]), flush=True)

print("\n900 步，%d seeds：" % SEEDS)
for kind in ("eventt", "union"):
    rs = [r for r in out if r["kind"] == kind]
    if not rs:
        continue
    print("  %-6s acc %.3f±%.3f  union %.2f%% (CV %.1f%%)  pair %.3f%% (CV %.1f%%)"
          % (kind, np.mean([r["acc"] for r in rs]), np.std([r["acc"] for r in rs], ddof=1),
             100 * np.mean([r["union_mean"] for r in rs]),
             100 * np.mean([r["union_block_cv"] for r in rs]),
             100 * np.mean([r["pair_mean"] for r in rs]),
             100 * np.mean([r["pair_block_cv"] for r in rs])))
print("UNION_CTL_OK")
