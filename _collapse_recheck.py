"""坍缩复测：§4b 的结论是在缺 STE 的旧实现上测的，用现实现重测。

指标：
  union_frac     每步活跃列占比（时间平均）
  distinct_frac  整个训练里发过火的单元占比  ← 坍缩的硬指标
配置：f=0.1%（§4b 的原配置），H∈{512,1024}，bias 冻结，3 seeds。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H_LIST, STEPS, LR, CLIP, BATCH = (512, 1024), 900, 5e-4, 1.0, 64
F = 0.001
task = tasks2.get("mqar4")
PATH = "results/collapse_recheck.json"

def train(H, seed):
    torch.manual_seed(seed)
    m = models2.EventBalRNN(task.n_in, H, f_target=F, learnable_bias=False)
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
    return {"H": H, "f": F, "seed": seed, "acc": round(acc, 4),
            "union": ex["union_frac"], "pair": ex["pair_rate"],
            "distinct": ex["distinct_frac"]}

def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
    have = {(r["H"], r["seed"]) for r in out}
    print("坍缩复测：f=0.1%%，H∈{512,1024}，有 STE，bias 冻结")
    print("§4b 旧读数（缺 STE）：H=512 并集 4.85%%，H=1024 并集 1.36%% acc 0.121")
    print("%5s %4s %8s %9s %10s" % ("H", "seed", "acc", "并集", "发过的单元"))
    for H in H_LIST:
        for seed in range(3):
            if (H, seed) in have:
                continue
            r = train(H, seed); out.append(r)
            io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
            print("%5d %4d %8.3f %8.2f%% %9.1f%%"
                  % (H, seed, r["acc"], 100 * r["union"], 100 * r["distinct"]), flush=True)
    print("\n=== 汇总 ===")
    for H in H_LIST:
        rs = [r for r in out if r["H"] == H]
        if rs:
            print("  H=%4d n=%d  acc %.3f  并集 %.2f%%  发过的单元 %.1f%%"
                  % (H, len(rs), np.mean([r["acc"] for r in rs]),
                     100 * np.mean([r["union"] for r in rs]),
                     100 * np.mean([r["distinct"] for r in rs])))
    print("COLLAPSE_RECHECK_OK")

if __name__ == "__main__":
    main()
