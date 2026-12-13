"""诊断：全局梯度裁剪 1.0 在高 H 下是否变成隐式降 lr。

假设：||g|| ∝ sqrt(参数量) ∝ H，于是同一 clip=1.0 在 H=4096 上把有效步长压得更小。
做法：两个宽度各跑 10 步，记录裁剪前的梯度范数。
"""
import numpy as np, torch, torch.nn as nn
import models2, tasks2

torch.set_num_threads(4)
task = tasks2.get("mqar4")

def probe(H, steps=10):
    torch.manual_seed(1)
    m, _ = models2.build("dense", task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=1e-4)
    lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(1235)
    norms = []
    for _ in range(steps):
        xb, yb = task.make_batch(64, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        g = torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1e9)
        norms.append(float(g))
        opt.step()
    return np.array(norms)

print("%6s %10s %10s %10s" % ("H", "||g|| 首步", "||g|| 末步", "参数量"))
res = {}
for H in (1024, 2048, 4096):
    n = probe(H)
    P = sum(p.numel() for p in models2.build("dense", task.n_in, H)[0].parameters())
    res[H] = float(n[-1])
    print("%6d %10.2f %10.2f %10d" % (H, n[0], n[-1], P))
print("\n末步范数比 (H=4096 / H=1024) = %.2f  → 同 clip=1.0 时有效步长被压小同样倍数"
      % (res[4096] / res[1024]))
print("若接近 4，说明「裁剪 1.0」在高 H 下等效于把 lr 除以 4。")
print("GRADNORM_OK")
