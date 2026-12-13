"""H=4096 精度对比：先给 dense 调 lr，再和 eventb 在同一协议下比。

协议与 ABBA 跑一致：seed=1、960 步、batch 64、rng=1235、eval n=256。
"""
import io, json, os
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, STEPS, BATCH = 4096, 960, 64
task = tasks2.get("mqar4")
PATH = "results/acc_h4096.json"

CFG = [("dense", 3e-4), ("dense", 5e-4), ("eventb@0.002", 5e-4)]
# dense@1e-4 的 0.059 已由 ABBA 那次跑给出（同协议：seed 1、960 步、rng 1235），不重复跑

def train(arch, lr, seed=1):
    torch.manual_seed(seed)
    m, _ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    lossf = nn.CrossEntropyLoss()
    rng = np.random.default_rng(1234 + seed)
    for _ in range(STEPS):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
    m.eval()
    with torch.no_grad():
        xe, ye = task.make_batch(256, np.random.default_rng(424242))
        oo = m(xe)
        acc = float((head(torch.stack([oo[t] for t in task.out_steps], 1))[:, 0].argmax(1)
                     == ye[:, 0]).float().mean())
    ex = m.extra() if hasattr(m, "extra") else {}
    return {"arch": arch, "lr": lr, "seed": seed, "steps": STEPS,
            "acc": round(acc, 4), "union": round(float(ex.get("union_frac", 1.0)), 4)}

def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    out = json.load(io.open(PATH, encoding="utf-8")) if os.path.exists(PATH) else []
    have = {(r["arch"], r["lr"]) for r in out}
    print("H=4096 精度（seed 1, 960 步, batch 64）—— 随机基线 0.0625")
    print("%-14s %8s %8s %8s" % ("arch", "lr", "acc", "并集"))
    for arch, lr in CFG:
        if (arch, lr) in have:
            continue
        r = train(arch, lr)
        out.append(r)
        io.open(PATH, "w", encoding="utf-8").write(json.dumps(out, indent=1))
        print("%-14s %8g %8.3f %7.1f%%" % (arch, lr, r["acc"], 100 * r["union"]), flush=True)
    print("\nACC_H4096_OK")

if __name__ == "__main__":
    main()
