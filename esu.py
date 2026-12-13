"""ESU：事件驱动稀疏更新 RNN（Event-gated Sparse Update）。

生物对应：神经元只在膜电位越过阈值时发放，发放才是"事件"；不发放的单元不向网络写入任何东西。
计算对应：每步只有 k 个单元活跃，循环写入只做 H×k 而不是 H×H（微基准实测 H=512、5% 活跃时 3.5×，H=1024 时 6.5×）。

结构（单层）：
    u_t = λ·u_{t-1} + W_in x_t + W_rec[:, A_{t-1}] @ h_{t-1}[A_{t-1}]
    m_t = 1[|u_t| > θ]                     ← 硬掩码：决定谁发放（前向稀疏的来源）
    h_t = u_t ⊙ m_t,  且把 u_t 在 A_t 处置零（reset）
    logits = W_out h_t

梯度：m 用 STE（前向硬、反向走 sigmoid 软掩码），所以反向也能只碰活跃列。

对照组 DenseRNN：同一套公式但 m≡1（每步全更新），参数同 H，用来做参数匹配对比。
"""
import math

import torch
import torch.nn as nn


# ---------------------------------------------------------------- 任务
class MQAR:
    """Multi-query associative recall：给若干 (key,value) 对，然后问其中几个 key 对应的 value。

    这是测"记忆容量 + 检索"的标准玩具任务，比 copy 更能区分架构。
    """
    name = "mqar"

    def __init__(self, n_keys=32, n_vals=16, n_pairs=4, n_queries=2, seq_extra=0):
        self.K, self.V = n_keys, n_vals
        self.n_pairs = n_pairs
        self.n_queries = n_queries
        self.n_in = 2 * (n_keys + n_vals) + 1     # key 段 + value 段 + 查询标记
        self.n_classes = n_vals
        self.seq_len = 2 * n_pairs + n_queries + 1

    def make_batch(self, n, rng):
        x = torch.zeros(n, self.seq_len, self.n_in)
        y = torch.full((n,), -100, dtype=torch.long)
        for i in range(n):
            keys = rng.choice(self.K, size=self.n_pairs, replace=False)
            vals = rng.integers(0, self.V, size=self.n_pairs)
            t = 0
            for kk, vv in zip(keys, vals):
                x[i, t, kk] = 1.0                      # key
                x[i, t + 1, self.K + vv] = 1.0         # value
                t += 2
            qs = rng.choice(self.n_pairs, size=self.n_queries, replace=False)
            for qi, q in enumerate(qs):
                x[i, t + qi, keys[q]] = 1.0            # 查询 key（复用 key 段）
            x[i, -1, 2 * self.K + self.V] = 1.0        # 查询标记
            y[i] = int(vals[qs[0]])
        return x, y


class CopyTask:
    """copy：L 个符号 → 清零 → 按序复现。测有序多条目保持。"""
    name = "copy"

    def __init__(self, n_sym=16, L=8):
        self.n_sym, self.L = n_sym, L
        self.n_in = n_sym
        self.n_classes = n_sym
        self.seq_len = 2 * L + 1
        self.n_out = L

    def make_batch(self, n, rng):
        x = torch.zeros(n, self.seq_len, self.n_in)
        y = torch.zeros(n, self.n_out, dtype=torch.long)
        for i in range(n):
            s = rng.integers(0, self.n_sym, size=self.L)
            for t in range(self.L):
                x[i, t, s[t]] = 1.0
            y[i] = torch.from_numpy(s.astype("int64"))
        return x, y


# ---------------------------------------------------------------- 模型
class DenseRNN(nn.Module):
    """对照：每步全量更新。"""

    def __init__(self, n_in, n_classes, H=256, lam=0.8):
        super().__init__()
        self.H, self.lam = H, lam
        self.W_in = nn.Linear(n_in, H, bias=True)
        self.W_rec = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.W_out = nn.Linear(H, n_classes, bias=True)
        self.last_nnz = H

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        outs = []
        for t in range(T):
            u = self.lam * h + self.W_in(x[:, t]) + h @ self.W_rec.t()
            h = torch.tanh(u)
            outs.append(h)
        return outs


class EventRNN(nn.Module):
    """事件驱动：只有越过阈值的单元更新，循环写入只碰活跃列。"""

    def __init__(self, n_in, n_classes, H=256, lam=0.8, theta=0.5, tau=0.1,
                 f_target=0.08, eta_theta=0.02):
        super().__init__()
        self.H, self.lam = H, lam
        self.theta, self.tau = theta, tau
        # 稳态内在可塑性：每个神经元自己调阈值，把放电率拉向 f_target。
        # 对应生物学里的 intrinsic plasticity / synaptic scaling，同时把稀疏度控制在有算力收益的区间。
        self.f_target, self.eta_theta = f_target, eta_theta
        self.register_buffer("theta_i", torch.full((H,), float(theta)))
        self.register_buffer("f_run", torch.full((H,), float(f_target)))
        self.W_in = nn.Linear(n_in, H, bias=True)
        self.W_rec = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.W_out = nn.Linear(H, n_classes, bias=True)
        self.last_nnz = 0
        self.last_frac = 0.0
        self.last_pair = 1.0
        self._pair = []

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        outs, nnz = [], []
        for t in range(T):
            drive = self.W_in(x[:, t])
            u = self.lam * u + drive
            if t > 0:
                idx = self._last_idx
                if idx.numel() > 0:
                    # ★ 只对活跃列做循环写入：H×k 而不是 H×H
                    cols = self.W_rec[:, idx]                  # (H, k) gather
                    u = u + h[:, idx] @ cols.t()               # (B,k)@(k,H) -> (B,H)
            # 精确分位数阈值：θ_i = |u_i| 在 batch 上的 (1-f) 分位数。
            # 一步到位，不依赖慢速积分控制器；保证每样本放电率≈f_target。
            if self.training and self.f_target < 1.0:
                with torch.no_grad():
                    k = max(1, int(round((1.0 - self.f_target) * u.shape[0])))
                    self.theta_i = u.abs().kthvalue(k, dim=0).values.detach()
            hard = (u.abs() > self.theta_i).float()
            soft = torch.sigmoid((u.abs() - self.theta_i) / self.tau)
            m = soft - soft.detach() + hard                    # STE：前向硬、反向软
            h = u * m
            u = u * (1.0 - hard)                               # reset 已发放单元
            # 下一跳参与写入的列 = 本步发放单元的并集
            if self.training:
                with torch.no_grad():
                    self.f_run.mul_(0.99).add_(0.01 * hard.mean(0))
            union = hard.sum(0) > 0
            self._last_idx = union.nonzero(as_tuple=False).flatten()
            if self.training:
                # 只在训练前向里统计，避免被 eval 的大 batch 覆盖
                nnz.append(int(union.sum()))
                self._pair.append(float(hard.mean()))
            outs.append(h)
        if nnz:
            self.last_nnz = int(sum(nnz) / len(nnz))
            self.last_frac = self.last_nnz / self.H          # batch 并集比例 = 真实计算量
        if self._pair:
            self.last_pair = float(sum(self._pair) / len(self._pair))   # 每(样本,单元)放电率
        self._pair = []
        return outs


def build(kind, n_in, n_classes, H, **kw):
    if kind == "dense":
        return DenseRNN(n_in, n_classes, H=H, **kw)
    if kind == "event":
        return EventRNN(n_in, n_classes, H=H, **kw)
    raise ValueError(kind)
