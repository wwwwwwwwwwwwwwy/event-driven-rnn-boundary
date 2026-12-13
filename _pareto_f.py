"""可用配置的 acc-vs-并集：EventBalRNN（STE + 阈值带梯度），f∈{0.002,0.005,0.01}。

与 §1c 的 2×2 同一实现（bias 冻结为 0、H=1024、900 步、lr=5e-4、clip=1.0、3 seeds），
所以三点同一脚本、同一口径——不再跨脚本拼。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, STEPS, LR, CLIP, BATCH = 1024, 900, 5e-4, 1.0, 64
task = tasks2.get("mqar4")
PATH = "results/pareto_f_usable.json"

def train(f, seed):
    torch.manual_seed(seed)
    m = models2.EventBalRNN(task.n_in, H, f_target=f, learnable_bias=False)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam([p for p in list(m.parameters()) + list(head.parameters())
                            if p.requires_grad], lr=LR)
    lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(7 + seed)
    for _ in range(STEPS):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_([p for p in opt.param_groups[0]["params"]], CLIP)
        opt.step()
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    ex = m.extra()
    return {"f": f, "seed": seed, "acc": round(acc, 4),
            "union": ex["union_frac"], "pair": ex["pair_rate"]}

def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
    have = {(r["f"], r["seed"]) for r in out}
    print("可用配置 acc-vs-并集（H=1024, 900 步, 3 seeds, bias 冻结）")
    print("%-8s %4s %8s %9s %8s" % ("f", "seed", "acc", "并集", "每对率"))
    for f in (0.002, 0.005, 0.01):
        for seed in range(3):
            if (f, seed) in have:
                continue
            r = train(f, seed); out.append(r)
            io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
            print("%-8g %4d %8.3f %8.2f%% %7.3f%%"
                  % (f, seed, r["acc"], 100 * r["union"], 100 * r["pair"]), flush=True)
    print("\n=== 汇总 ===")
    for f in (0.002, 0.005, 0.01):
        rs = [r for r in out if r["f"] == f]
        if rs:
            print("  f=%-6g n=%d  acc %.3f±%.3f  并集 %.2f%%"
                  % (f, len(rs), np.mean([r["acc"] for r in rs]),
                     np.std([r["acc"] for r in rs], ddof=1),
                     100 * np.mean([r["union"] for r in rs])))
    print("PARETO_F_OK")

if __name__ == "__main__":
    main()
