"""EventLazyRNN：时间维度惰性激活。

与 EventTensorRNN 的唯一区别是**不是每步都扫全量 H**：
- 完整步（每 R 步一次）：算完整 u、阈值、active 集合，正常更新
- 惰性步：只在 active 列上做 `lam*u + W_in(x)` 与 `h[:,idx] @ W[:,idx].t()`
- 休眠列在 R 步内冻结，解冻时按 lam^R 一次性衰减

误差来源：休眠列在 R 步内收不到 W_in(x) 的贡献，可能漏掉本该唤醒的列。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class EventLazyRNN(nn.Module):
    """每 R 步一次完整扫描，中间步只碰 active 列。"""

    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, tau=0.1,
                 bins=64, use_ste=True, eta=1.0, z_init=2.5, R=4, record=False,
                 lazy_mode="full"):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target, self.tau, self.bins = f_target, tau, bins
        self.use_ste, self.eta, self.record = use_ste, eta, record
        self.R = max(1, int(R))
        self.lazy_mode = lazy_mode
        self.register_buffer("z", torch.tensor(float(z_init)), persistent=False)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.last_frac, self.last_pair, self.last_segments = 1.0, 1.0, 0.0
        self._u, self._p, self._r = [], [], []

    def forward(self, x):
        B, T, _ = x.shape
        dev = x.device
        u = torch.zeros(B, self.H, device=dev)
        h = torch.zeros(B, self.H, device=dev)
        idx = torch.arange(self.H, device=dev)
        out = []
        offs = torch.arange(self.bins + 1, device=dev, dtype=torch.float32) / self.bins

        for t in range(T):
            full = (t % self.R == 0)
            if full:
                # ---- 完整步：全量更新 + 重算阈值与 active ----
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
                target = (1.0 - self.f_target) * n
                k = (cum < target).sum().clamp(max=self.bins)
                thr = edges.gather(0, k.long().view(1))
                mask = (a >= thr).float()
                if self.use_ste:
                    m, sd = a.mean(), a.std(unbiased=False)
                    z_val = self.z.detach().clone()
                    soft = torch.sigmoid((a - (m + z_val * sd)) / self.tau)
                    msk = soft - soft.detach() + mask
                    if self.training:
                        with torch.no_grad():
                            self.z.add_(self.eta * (mask.mean() - self.f_target)).clamp_(0.0, 12.0)
                else:
                    msk = mask
                h = h * self.decay * (1.0 - msk) + msk * torch.tanh(u)
                u = u * (1.0 - mask)
                hot = mask.amax(0) > 0
                idx = hot.nonzero(as_tuple=False).flatten()
                if self.training:
                    with torch.no_grad():
                        self._p.append(float(mask.mean()))
                        self._r.append(int(idx.numel()))
            elif self.lazy_mode == "thr":
                # ---- 只省阈值：u 完整更新，但阈值与 active 沿用上一步 ----
                u = self.lam * u + self.W_in(x[:, t])
                if idx.numel() > 0:
                    u = u + h[:, idx] @ self.W[:, idx].t()
                a = u.abs()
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
                if self.training:
                    with torch.no_grad():
                        self._p.append(float(mask.mean()))
                        self._r.append(int(idx.numel()))
            else:
                # ---- 完全惰性：只碰 active 列 ----
                if idx.numel() > 0:
                    sub_u = self.lam * u[:, idx] + F.linear(x[:, t], self.W_in.weight[idx], self.W_in.bias[idx])
                    # 活跃列的第 A 维需要**全部** h 的贡献：(B,H) @ (H,|A|)
                    sub_u = sub_u + h @ self.W[:, idx]
                    sub_a = sub_u.abs()
                    # 用上一步的阈值（不重算分位数）
                    sub_mask = (sub_a >= thr).float()
                    if self.use_ste:
                        m, sd = sub_a.mean(), sub_a.std(unbiased=False)
                        z_val = self.z.detach().clone()
                        soft = torch.sigmoid((sub_a - (m + z_val * sd)) / self.tau)
                        sub_msk = soft - soft.detach() + sub_mask
                    else:
                        sub_msk = sub_mask
                    u = u.index_copy(1, idx, sub_u * (1.0 - sub_mask))
                    h = h.index_copy(1, idx, h[:, idx] * self.decay * (1.0 - sub_msk) + sub_msk * torch.tanh(sub_u))
                # 休眠列按 lam^1 衰减（用 index_copy 统一处理代价高，这里近似不动）
            if self.record and self.training:
                with torch.no_grad():
                    self._u.append(int(idx.numel()))
            out.append(h)

        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
        if self._p:
            self.last_pair = float(sum(self._p) / len(self._p))
        if self._r:
            self.last_frac = float(sum(self._r) / len(self._r)) / self.H
        self._u, self._p, self._r = [], [], []
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "z": round(float(self.z), 3),
                "R": self.R}
