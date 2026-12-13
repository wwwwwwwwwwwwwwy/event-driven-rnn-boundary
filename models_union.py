"""EventUnionRNN：把控制变量从 per-sample 放电率换成**并集**。

动机（§7b 第 2 条约束）：成本由 gather 的列数（并集）决定，而现有控制器盯的是
per-sample 放电率。两者由 batch 内的重合度连接，重合度是训练学出来的，
所以「钉住放电率」不等于「钉住成本」。

本类把 `z` 控制器直接接到 union 上：union > target 就把 z 推大（阈值变高 → 选得更少）。
阈值仍走 mean + z·std 的可微路径，梯度不受影响。
"""
import math
import torch
import torch.nn as nn


class EventUnionRNN(nn.Module):
    """直接控制并集。数值通路与 eventt 相同，只有控制器的输入不同。"""

    fam = "event"

    def __init__(self, n_in, H, lam=0.8, u_target=0.06, decay=0.9, tau=0.1,
                 bins=64, use_ste=True, eta=0.5, z_init=2.5, record=True):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.u_target, self.tau, self.bins = u_target, tau, bins
        self.use_ste, self.eta, self.record = use_ste, eta, record
        self.register_buffer("z", torch.tensor(float(z_init)), persistent=False)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.last_frac, self.last_pair, self.last_segments = 1.0, 1.0, 0.0
        self._u, self._p = [], []

    def forward(self, x):
        B, T, _ = x.shape
        dev = x.device
        u = torch.zeros(B, self.H, device=dev)
        h = torch.zeros(B, self.H, device=dev)
        idx = torch.arange(self.H, device=dev)
        out = []
        offs = torch.arange(self.bins + 1, device=dev, dtype=torch.float32) / self.bins
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            a = u.abs()
            flat = a.flatten()
            n = flat.numel()
            lo, hi = torch.aminmax(flat)
            span = (hi - lo).clamp(min=1e-6)
            edges = lo + span * offs
            b = torch.bucketize(flat, edges)
            cnt = torch.bincount(b, minlength=self.bins + 2)[: self.bins + 1]
            cum = torch.cumsum(cnt, 0)
            k = (cum < (1.0 - 0.002) * n).sum().clamp(max=self.bins)   # 仅用于给 mask 定初值
            thr = edges.gather(0, k.long().view(1))
            mask = (a >= thr).float()
            if self.use_ste:
                m, sd = a.mean(), a.std(unbiased=False)
                z_val = self.z.detach().clone()
                soft = torch.sigmoid((a - (m + z_val * sd)) / self.tau)
                msk = soft - soft.detach() + mask
            else:
                msk = mask
            h = h * self.decay * (1.0 - msk) + msk * torch.tanh(u)
            u = u * (1.0 - mask)
            hot = mask.amax(0) > 0
            idx = hot.nonzero(as_tuple=False).flatten()
            # ---- 控制器接在并集上 ----
            if self.training:
                with torch.no_grad():
                    union = hot.float().mean()
                    self.z.add_(self.eta * (union - self.u_target)).clamp_(0.0, 12.0)
                    if self.record:
                        self._u.append(int(idx.numel()))
                        self._p.append(float(mask.mean()))
            out.append(h)
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p))
        self._u, self._p = [], []
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "z": round(float(self.z), 3)}
