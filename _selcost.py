"""选择成本分解：把 eventb 的一步拆成「选择 / 传播」，看慢在哪。

三个前向（只有前向，不含优化器）：
  dense              纯稠密循环
  eventb_full        真实实现（kthvalue 选择 + STE + gather）
  eventb_nosel       把 kthvalue 换成冻结常数阈值（等于零选择成本，其余不变）
若 eventb_nosel 仍慢于 dense，说明慢的不是选择，是 gather/mask 本身。
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, BATCH, STEPS = 1024, 64, 60
task = tasks2.get("mqar4")
torch.set_num_threads(int(os.environ.get("THREADS", "6")))

class NoSel(models2.EventBalRNN):
    """把每步 kthvalue 换成冻结阈值：其余（STE、gather、mask）完全不变。"""
    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        thr = torch.tensor(0.5, device=x.device)
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            score = u.abs() + self.bias
            mask = (score >= thr).float()
            idx = (mask.amax(0) > 0).nonzero(as_tuple=False).flatten()
            soft = torch.sigmoid((score - thr) / 0.1)
            m = soft - soft.detach() + mask
            h = h * self.decay * (1.0 - m) + m * torch.tanh(u)
            u = u * (1.0 - mask)
            out.append(h)
        return out

def bench(make, rng, n=STEPS):
    m = make(); xs = [task.make_batch(BATCH, rng)[0] for _ in range(4)]
    for i in range(3):
        m(xs[i % 4])
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(n):
            m(xs[i % 4])
    return (time.perf_counter() - t0) / n * 1000

rng = np.random.default_rng(0)
torch.manual_seed(0)
res = {}
for name, make in (
        ("dense", lambda: models2.DenseRNN(task.n_in, H)),
        ("eventb_full", lambda: models2.EventBalRNN(task.n_in, H, f_target=0.002,
                                                    learnable_bias=False)),
        ("eventb_nosel", lambda: NoSel(task.n_in, H, f_target=0.002, learnable_bias=False))):
    ms = bench(make, np.random.default_rng(0))
    res[name] = round(ms, 2)
    print("%-14s %.2f ms/step（前向）" % (name, ms), flush=True)

print("\n选择成本 = full - nosel = %.2f ms  (%.0f%% of full)"
      % (res["eventb_full"] - res["eventb_nosel"],
         100 * (res["eventb_full"] - res["eventb_nosel"]) / res["eventb_full"]))
print("传播成本 = nosel / dense = %.2fx" % (res["eventb_nosel"] / res["dense"]))
io.open("results/selection_cost.json", "w", encoding="utf-8").write(json.dumps(res, indent=1))
print("wrote results/selection_cost.json\nSELCOST_OK")
