"""架构库：全部返回 hidden 序列（list of (B,H)），读出层统一在主循环里。

设计原则：每个架构只写"状态怎么更新"，其余（读出、损失、评估）共享，
这样参数匹配、学习率校准、失败率统计对所有架构一视同仁。
"""
import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseRNN(nn.Module):
    """基准：全连接循环，每步全量更新。"""
    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, lam
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ self.W.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SparseGRU(nn.Module):
    """GRU + 块轮转（§4aw 的门控×覆盖率面）。

    用 GRUCell 手写循环，每步只把 1/K 的维度替换成 GRU 的输出。
    """

    fam = "rnn"

    def __init__(self, n_in, H, K=16, f_target=None):
        super().__init__()
        self.H, self.K = H, int(K)
        self.block = max(1, H // int(K))
        self.cell = nn.GRUCell(n_in, H)
        self.last_frac = float(self.block) / H
        self.last_pair = self.last_frac

    def forward(self, x):
        Bn, T, _ = x.shape
        h = torch.zeros(Bn, self.H, device=x.device)
        out = []
        blk = self.block
        for t in range(T):
            lo = (t % self.K) * blk
            hi = min(self.H, lo + blk)
            new = self.cell(x[:, t], h)
            h = torch.cat([h[:, :lo], new[:, lo:hi], h[:, hi:]], dim=1)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4), "pair_rate": round(self.last_pair, 5),
                "z": 0.0, "segments": 0.0}


class ReluElmanRNN(DenseRNN):
    """Elman RNN，激活换成 ReLU（§4av）。

    ACL 2018《On the Practical Computational Power of Finite Precision RNNs》
    说 LSTM 与 ReLU-Elman 严格强于「squashing 激活的 RNN 和 GRU」。
    §4au 发现 tanh-Elman 在 mqar8 上崩到 0.065，这里是那个归因的收窄实验。
    """

    fam = "rnn"

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.relu(self.lam * h + self.W_in(x[:, t]) + h @ self.W.t())
            out.append(h)
        return out


class GRUNet(nn.Module):
    fam = "rnn"

    def __init__(self, n_in, H):
        super().__init__()
        self.rnn = nn.GRU(n_in, H, batch_first=True)

    def forward(self, x):
        h, _ = self.rnn(x)
        return [h[:, t] for t in range(x.shape[1])]

    def extra(self):
        return {}


class LSTMNet(nn.Module):
    fam = "rnn"

    def __init__(self, n_in, H):
        super().__init__()
        self.rnn = nn.LSTM(n_in, H, batch_first=True)

    def forward(self, x):
        h, _ = self.rnn(x)
        return [h[:, t] for t in range(x.shape[1])]

    def extra(self):
        return {}


class BlockDiagRNN(nn.Module):
    """块对角循环：nb 个独立块，块间无连接。参数比同 H 稠密少 nb 倍。"""
    fam = "rnn"

    def __init__(self, n_in, H, nb=8, lam=0.8):
        super().__init__()
        assert H % nb == 0
        self.H, self.nb, self.bs, self.lam = H, nb, H // nb, lam
        self.W_in = nn.Linear(n_in, H)
        self.Wb = nn.Parameter(torch.randn(nb, self.bs, self.bs) * (1.2 / math.sqrt(self.bs)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.nb, self.bs, device=x.device)
        out = []
        for t in range(T):
            rec = torch.einsum("bnj,nij->bni", h, self.Wb)
            u = torch.tanh(self.lam * h + self.W_in(x[:, t]).view(B, self.nb, self.bs) + rec)
            h = u
            out.append(h.reshape(B, self.H))
        return out

    def extra(self):
        return {}


class DiagSSM(nn.Module):
    """对角状态空间（S4-lite）：A 为可学习对角衰减，输入直接驱动。"""
    fam = "ssm"

    def __init__(self, n_in, H):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.log_a = nn.Parameter(torch.linspace(-1.0, 0.5, H))   # 多时间尺度
        self.W_out_state = nn.Parameter(torch.randn(H) * 0.1)

    def forward(self, x):
        B, T, _ = x.shape
        a = torch.sigmoid(self.log_a)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = a * h + (1 - a) * torch.tanh(self.W_in(x[:, t]))
            out.append(h)
        return out

    def extra(self):
        return {}


class AttnBlock(nn.Module):
    """小型因果自注意力（1 层），作为"transformer 类"参照。"""
    fam = "attn"

    def __init__(self, n_in, H, n_head=4):
        super().__init__()
        self.H, self.nh = H, n_head
        self.embed = nn.Linear(n_in, H)
        self.qkv = nn.Linear(H, 3 * H)
        self.proj = nn.Linear(H, H)
        self.ln = nn.LayerNorm(H)

    def forward(self, x):
        B, T, _ = x.shape
        e = self.embed(x)
        q, k, v = self.qkv(e).chunk(3, dim=-1)
        d = self.H // self.nh
        q = q.view(B, T, self.nh, d).transpose(1, 2)
        k = k.view(B, T, self.nh, d).transpose(1, 2)
        v = v.view(B, T, self.nh, d).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, self.H)
        o = self.ln(e + self.proj(o))
        return [o[:, t] for t in range(T)]

    def extra(self):
        return {}


class HopfieldMem(nn.Module):
    """现代 Hopfield / 联想记忆：维护一个 key-value 记忆槽，按相似度检索。"""
    fam = "mem"

    def __init__(self, n_in, H, n_slots=32, beta=8.0):
        super().__init__()
        self.H, self.S, self.beta = H, n_slots, beta
        self.W_in = nn.Linear(n_in, H)
        self.keys = nn.Parameter(torch.randn(n_slots, H) * 0.5)
        self.vals = nn.Parameter(torch.zeros(n_slots, H))

    def forward(self, x):
        B, T, _ = x.shape
        out = []
        for t in range(T):
            q = self.W_in(x[:, t])
            w = (self.beta * q @ self.keys.t()).softmax(-1)      # (B,S)
            r = w @ self.vals
            out.append(torch.tanh(q + r))
        return out

    def extra(self):
        return {}


class DeltaNet(nn.Module):
    """Delta 规则 / 线性注意力式快权重：S 为 (H,H) 记忆，按误差修正写入。"""
    fam = "mem"

    def __init__(self, n_in, H, eta=0.5):
        super().__init__()
        self.H, self.eta = H, eta
        self.W_in = nn.Linear(n_in, H)
        self.W_k = nn.Linear(H, H, bias=False)
        self.W_v = nn.Linear(H, H, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        S = torch.zeros(B, self.H, self.H, device=x.device)
        out = []
        for t in range(T):
            q = torch.tanh(self.W_in(x[:, t]))
            k = torch.tanh(self.W_k(q))
            v = self.W_v(q)
            recall = torch.einsum("bi,bij->bj", k, S)
            S = S + self.eta * torch.einsum("bi,bj->bij", k, v - recall)
            out.append(torch.tanh(q + torch.einsum("bi,bij->bj", k, S)))
        return out

    def extra(self):
        return {}


class EventRNN(nn.Module):
    """事件驱动：只有越过阈值的单元更新；循环写入只碰 batch 并集里的行。

    f_target 控制每 (样本,单元) 的放电率；batch 并集 ≈ 1-(1-f)^B，决定真实计算量。
    """
    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.05, tau=0.1, decay=0.9):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target, self.tau = f_target, tau
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.last_frac, self.last_pair, self.last_nnz = 1.0, 1.0, H
        self._pair, self._nnz = [], []

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            # 全局 top-K：在整个 (B,H) 上取 K = f * B * H 个最大膜电位。
            # 好处：放电率精确可控，不受 batch 离散化限制（分位数法只能取 1/B 的倍数）。
            K = max(1, int(round(self.f_target * B * self.H)))
            scores = u.abs().flatten()
            thr = scores.kthvalue(scores.numel() - K + 1).values
            hard = (u.abs() >= thr).float()
            soft = torch.sigmoid((u.abs() - thr) / self.tau)
            m = soft - soft.detach() + hard
            # ★ 修正：h 是持久广播状态（未发放按 decay 保持），发放单元取新值。
            #   旧写法 h = u*m 让读出层在末步只看到 f×H 个非零单元（f=0.2% 时只剩 1 个）→ 全部停在机会线。
            h = h * self.decay * (1.0 - m) + m * torch.tanh(u)
            u = u * (1.0 - hard)
            union = hard.sum(0) > 0
            idx = union.nonzero(as_tuple=False).flatten()
            if self.training:
                self._nnz.append(int(union.sum()))
                self._pair.append(float(hard.mean()))
            out.append(h)
        if self._nnz:
            self.last_nnz = int(sum(self._nnz) / len(self._nnz))
            self.last_frac = self.last_nnz / self.H
            self.last_pair = float(sum(self._pair) / len(self._pair))
        self._nnz, self._pair = [], []
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "z": round(float(self.z), 3)}




class EventFastRNN(nn.Module):
    """事件驱动快版：反馈控制器调阈值（无排序）+ torch.where 选分支（无 STE）。

    三点优化（依据分段计时：top-K 占理论下限 65%，sigmoid 软掩码纯属多余）：
      1. 阈值用比例控制器逼近目标放电率：thr += eta*(实际率 - f_target)。O(BH) 比较，无排序。
      2. 不需要 STE：h = where(mask, tanh(u), h*decay)，梯度自然从被选中的分支流回。
      3. 循环写入仍只碰活跃列（并集），这是算力节省的来源。
    """
    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, eta=0.02, exact_rate=False):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target, self.eta = f_target, eta
        self.exact_rate = exact_rate
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.register_buffer("thr", torch.tensor(0.5))
        self.last_frac, self.last_pair = 1.0, 1.0
        self._u, self._p = [], []

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            if self.exact_rate:
                K = max(1, int(round(self.f_target * B * self.H)))
                flat = u.abs().flatten()
                self.thr = flat.kthvalue(flat.numel() - K + 1).values.detach()
            mask = u.abs() >= self.thr
            if self.training:
                with torch.no_grad():
                    rate = mask.float().mean()
                    self.thr.add_(self.eta * (rate - self.f_target) * u.abs().mean().clamp(min=1e-3))
                    self._u.append(int((mask.any(0)).sum()))
                    self._p.append(float(rate))
            h = torch.where(mask, torch.tanh(u), h * self.decay)
            u = torch.where(mask, torch.zeros_like(u), u)
            idx = mask.any(0).nonzero(as_tuple=False).flatten()
            out.append(h)
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p))
        self._u, self._p = [], []
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5)}




class EventOptRNN(nn.Module):
    """mask-aware 优化版：摊销阈值 + amax 取索引 + 复用 |u|。

    优化点（依据实测：gather 本身比稠密快 2.4x，所以瓶颈在别处）：
      1. 阈值每 R 步算一次（摊销 top-K），中间复用；
      2. 用 |u|.amax(0) >= thr 直接得到活跃单元，避免构造 (B,H) 布尔掩码再 any/nonzero；
      3. |u| 只算一次，掩码与 where 复用同一个张量。
    """
    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, refresh=1):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target, self.refresh = f_target, refresh
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.register_buffer("thr", torch.tensor(0.5))
        self.last_frac, self.last_pair = 1.0, 1.0
        self._u, self._p = [], []

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        out = []
        step = 0
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            auc = u.abs()
            if self.training and (step % self.refresh == 0):
                with torch.no_grad():
                    K = max(1, int(round(self.f_target * B * self.H)))
                    flat = auc.flatten()
                    self.thr = flat.kthvalue(flat.numel() - K + 1).values.detach()
            hot = auc.amax(0) >= self.thr          # (H,) 布尔，不经 (B,H)
            idx = hot.nonzero().flatten()
            mask = auc >= self.thr                 # 仍需 (B,H) 做 where
            h = torch.where(mask, torch.tanh(u), h * self.decay)
            u = torch.where(mask, torch.zeros_like(u), u)
            if self.training:
                self._p.append(float(mask.float().mean()))
                self._u.append(int(idx.numel()))
            out.append(h)
            step += 1
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p))
        self._u, self._p = [], []
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5)}



class _SparseMM(torch.autograd.Function):
    """mask-aware 自定义反向：只对活跃列算 grad_W，再 scatter 回去。

    通用 index_select 的反向会把梯度摊成完整的 H×H；这里显式只算 k 列。
    """
    @staticmethod
    def forward(ctx, hk, Wk, idx, H):
        ctx.save_for_backward(hk, Wk)
        ctx.idx = idx
        ctx.H = H
        return hk @ Wk                         # (B,k) @ (k,H) -> (B,H)

    @staticmethod
    def backward(ctx, g):
        hk, Wk = ctx.saved_tensors              # hk (B,k), Wk (k,H)
        grad_hk = g @ Wk.t()                    # (B,H)@(H,k) -> (B,k)
        grad_Wk = hk.t() @ g                    # (k,B)@(B,H) -> (k,H)
        return grad_hk, grad_Wk, None, None


class EventQRNN(nn.Module):
    """事件驱动 + 摊销阈值（范数归一）+ mask-aware 自定义反向。

    三个改动，各自针对一处实测开销：
      1. 阈值每 refresh 步算一次，中间按 |u| 的均值等比缩放（解决"u 增长导致失效"）；
      2. 循环写入用 _SparseMM，反向只算活跃列的 grad_W；
      3. 用 amax(0) 取活跃单元，不构造 (B,H) 掩码再 any/nonzero。
    """
    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, refresh=5, clip=3.0):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target, self.refresh, self.clip = f_target, refresh, clip
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.register_buffer("thr", torch.tensor(0.5))
        self.register_buffer("scale", torch.tensor(1.0))
        self.last_frac, self.last_pair = 1.0, 1.0
        self._u, self._p = [], []

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        out, step = [], 0
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                Wk = self.W[:, idx]                       # (H,k)
                u = u + _SparseMM.apply(h[:, idx], Wk.t(), idx, self.H)
            auc = u.abs()
            mean_auc = auc.mean()
            if self.training and (step % self.refresh == 0):
                with torch.no_grad():
                    K = max(1, int(round(self.f_target * B * self.H)))
                    flat = auc.detach().flatten()
                    self.thr = flat.kthvalue(flat.numel() - K + 1).values.detach()
                    self.scale = mean_auc.detach().clamp(min=1e-6)
            thr_eff = self.thr * (mean_auc / (self.scale + 1e-8)).clamp(1.0 / self.clip, self.clip)
            hot = auc.amax(0) >= thr_eff
            idx = hot.nonzero().flatten()
            mask = auc >= thr_eff
            h = torch.where(mask, torch.tanh(u), h * self.decay)
            u = torch.where(mask, torch.zeros_like(u), u)
            if self.training:
                self._p.append(float(mask.float().mean()))
                self._u.append(int(idx.numel()))
            out.append(h)
            step += 1
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p))
        self._u, self._p = [], []
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4), "pair_rate": round(self.last_pair, 5)}



class EventGRNN(nn.Module):
    """门控限制到活跃列：把两次完整 (B,H) 的 where 换成 一次 (B,H) 乘 + 只对 (B,k) 运算。

    这是纯 PyTorch 能做到的最后一种融合（没有编译器/GPU 时的替代）。
    """
    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target = f_target
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.register_buffer("thr", torch.tensor(0.5))
        self.last_frac, self.last_pair = 1.0, 1.0
        self._u, self._p = [], []

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            auc = u.abs()
            if self.training:
                with torch.no_grad():
                    K = max(1, int(round(self.f_target * B * self.H)))
                    flat = auc.detach().flatten()
                    self.thr = flat.kthvalue(flat.numel() - K + 1).values.detach()
            hot = auc.amax(0) >= self.thr           # (H,)
            idx = hot.nonzero().flatten()
            if idx.numel() > 0:
                sub = u[:, idx]                      # (B,k)
                m = auc[:, idx] >= self.thr          # (B,k) 只对活跃列
                hn = torch.where(m, torch.tanh(sub), h[:, idx] * self.decay)
                h = h * self.decay
                h = h.index_copy(1, idx, hn)
                u = u * (1.0 - hot.to(u.dtype))      # 一次广播乘，替代完整 where
                if self.training:
                    self._p.append(float(m.float().mean()) * idx.numel() / self.H)
            out.append(h)
            if self.training:
                self._u.append(int(idx.numel()))
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p)) if self._p else 0.0
        self._u, self._p = [], []
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4), "pair_rate": round(self.last_pair, 5)}



class EventBalRNN(nn.Module):
    """抗坍缩版：可学习阈值偏置 + 负载均衡损失。

    坍缩的机制是「少数单元被反复选中」。两处针对性修改：
      1. 每个单元一个可学习阈值偏置 b_i，让不同单元的发放难度可以分化；
      2. 负载均衡项：惩罚各单元实际放电率偏离均值（等价于让放电在单元间摊平）。
    注意：均衡会让「并集」上升（更多不同单元参与），所以这会牺牲墙钟——这是 §8 的预判。
    """
    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9,
                 use_ste=True, detach_thr=False, learnable_bias=True):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target = f_target
        self.use_ste, self.detach_thr = use_ste, detach_thr
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.bias = nn.Parameter(torch.zeros(H))       # 可学习阈值偏置
        if not learnable_bias:
            self.bias.requires_grad_(False)
        self.register_buffer("thr", torch.tensor(0.5))
        self.last_frac, self.last_pair = 1.0, 1.0
        self.last_bal = 0.0
        self.soft_rate = None
        self._u, self._p, self._bal = [], [], []
        # 坍缩的硬指标：整个训练里到底有多少个不同单元发过火。
        self.register_buffer("ever", torch.zeros(H, dtype=torch.bool), persistent=False)

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            score = u.abs() + self.bias          # 偏置参与选择
            # ★ 阈值必须参与梯度（每步都算、不 detach）。
            #   注意：早先注释里写的「detach 掉会让 acc 从 0.160 掉到 0.059」已作废——
            #   那是在两个不同的类之间比（§1b 勘误）。受控的 2×2 结果是：
            #   STE=1 时 detach 阈值 acc 0.122 / 并集 3.7%，不 detach 是 0.288 / 9.9%（§1c）。
            K = max(1, int(round(self.f_target * B * self.H)))
            flat = score.flatten()
            thr = flat.kthvalue(flat.numel() - K + 1).values
            if self.detach_thr:
                thr = thr.detach()
            mask = (score >= thr).float()
            hot = mask.amax(0) > 0
            idx = hot.nonzero().flatten()
            if self.use_ste:
                soft = torch.sigmoid((score - thr) / 0.1)
                m = soft - soft.detach() + mask
            else:
                m = mask
            h = h * self.decay * (1.0 - m) + m * torch.tanh(u)
            u = u * (1.0 - mask)
            if self.training:
                # 可微软放电率：硬掩码对 bias 不可导，均衡损失必须走 soft 路径
                soft_rate = torch.sigmoid((score - thr) / 0.1).mean(0)   # (H,)
                self.soft_rate = soft_rate
                bal_t = ((soft_rate - soft_rate.mean()) ** 2).mean()
                self._bal.append(float(bal_t.detach()))
                self._p.append(float(mask.float().mean()))
                self._u.append(int(idx.numel()))
            self.ever |= hot
            out.append(h)
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p))
            self.last_bal = float(sum(self._bal) / len(self._bal))
        self._u, self._p, self._bal = [], [], []
        return out

    def reset_ever(self):
        self.ever.zero_()

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "balance": round(self.last_bal, 6),
                "distinct_frac": round(float(self.ever.float().mean()), 4)}

class EventNormRNN(nn.Module):
    """事件驱动，但**不做排序**：阈值 = mean(|u|) + z * std(|u|)。

    动机（见 §9c 的耗时拆解）：kthvalue 占前向的 47%，比它要筛的那次 matmul 还贵。
    这里用两个 O(BH) 的归约 + 一个**无量纲**标量 z 代替排序：
      thr = mean + z*std
      z  ← z + eta * (实测放电率 - f_target)      # z 无量纲，不会像旧控制器那样被 |u| 尺度拖死
    阈值依赖 a=|u|，所以梯度会穿过它（与 §1c 的「阈值必须带梯度」一致）。
    """

    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, tau=0.1,
                 eta=1.0, z_init=2.5, use_ste=True):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target, self.tau, self.eta = f_target, tau, eta
        self.use_ste = use_ste
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.register_buffer("z", torch.tensor(float(z_init)), persistent=False)
        self.last_frac, self.last_pair = 1.0, 1.0
        self._u, self._p = [], []

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            a = u.abs()
            m = a.mean()
            sd = a.std(unbiased=False)
            # z 只取标量值（buffer 每步原地更新，不能进图）；阈值仍依赖 m/sd，梯度照常穿过
            thr = m + self.z.item() * sd   # item(): 纯 Python 标量，不参与 autograd 版本计数
            mask = (a >= thr).float()
            if self.use_ste:
                soft = torch.sigmoid((a - thr) / self.tau)
                msk = soft - soft.detach() + mask
            else:
                msk = mask
            h = h * self.decay * (1.0 - msk) + msk * torch.tanh(u)
            u = u * (1.0 - mask)
            hot = mask.amax(0) > 0
            idx = hot.nonzero().flatten()
            if self.training:
                with torch.no_grad():
                    rate = mask.mean()
                    self.z.add_(self.eta * (rate - self.f_target)).clamp_(0.0, 12.0)
                    self._u.append(int(idx.numel()))
                    self._p.append(float(rate))
            out.append(h)
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p))
        self._u, self._p = [], []
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "z": round(float(self.z), 4)}


class EventHistRNN(nn.Module):
    """事件驱动：用**直方图分位数**定阈值——不排序，但每步的活跃数被钉住。

    动机（§4f）：去掉排序的 z-score 阈值虽然省了 47% 的前向，但列数随分布浮动，
    块间耗时 CV 从 1~2% 涨到 20%，比值因此不可靠。
    直方图分位数用 O(n·log(bins)) 的分箱 + 累加代替排序，同时把 K 钉在 f·B·H 附近。
    """

    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, tau=0.1,
                 bins=64, use_ste=True, eta=1.0, z_init=2.5):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target, self.tau, self.bins = f_target, tau, bins
        self.use_ste, self.eta = use_ste, eta
        self.register_buffer("z", torch.tensor(float(z_init)), persistent=False)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.last_frac, self.last_pair = 1.0, 1.0
        self.last_segments = 0.0
        self.last_absmin, self.last_absmax = 0.0, 0.0
        self.last_denorm = 0.0
        self.last_span = 0.0
        self.last_gap = 0.0
        self._u, self._p, self._s = [], [], []
        self._amin, self._amax, self._dn = [], [], []
        self._sp, self._gp = [], []
        self._sp, self._gp = [], []

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            a = u.abs()
            flat = a.flatten()
            n = flat.numel()
            lo = float(flat.min().detach())
            hi = float(flat.max().detach())
            span = max(hi - lo, 1e-6)
            edges = torch.linspace(lo, hi, self.bins + 1, device=a.device)
            b = torch.bucketize(flat, edges)
            cnt = torch.bincount(b, minlength=self.bins + 2)[: self.bins + 1]
            cum = torch.cumsum(cnt, 0)
            target = (1.0 - self.f_target) * n
            k = int((cum < target).sum().clamp(max=self.bins))
            thr_budget = edges[k] if k < self.bins else edges[-1]   # 钉工作量，不可微
            mask = (a >= thr_budget).float()
            if self.use_ste:
                # 梯度路径单独走：用可微的 mean + z·std 当软阈值。
                # 直方图阈值只负责「每步做多少事」，不负责传梯度（§1c：没有阈值梯度精度会塌）。
                m = a.mean()
                sd = a.std(unbiased=False)
                thr_soft = m + self.z.item() * sd
                soft = torch.sigmoid((a - thr_soft) / self.tau)
                msk = soft - soft.detach() + mask
                if self.training:
                    with torch.no_grad():
                        rate = mask.mean()
                        self.z.add_(self.eta * (rate - self.f_target)).clamp_(0.0, 12.0)
            else:
                msk = mask
            h = h * self.decay * (1.0 - msk) + msk * torch.tanh(u)
            u = u * (1.0 - mask)
            hot = mask.amax(0) > 0
            idx = hot.nonzero().flatten()
            if self.training:
                with torch.no_grad():
                    self._u.append(int(idx.numel()))
                    self._p.append(float(mask.mean()))
                    if idx.numel() > 1:
                        self._s.append(int((idx[1:] - idx[:-1] > 1).sum()) + 1)
                    else:
                        self._s.append(int(idx.numel()))
                    self._amin.append(float(a.min()))
                    self._amax.append(float(a.max()))
                    self._dn.append(int((a < 1.1754944e-38).sum()))
                    if idx.numel() > 1:
                        self._sp.append(int(idx[-1] - idx[0]))
                        self._gp.append(float((idx[1:] - idx[:-1]).float().mean()))
                    else:
                        self._sp.append(0)
                        self._gp.append(0.0)
            out.append(h)
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p))
        if self._s:
            self.last_segments = float(sum(self._s) / len(self._s))
        if self._amin:
            self.last_absmin = float(min(self._amin))
            self.last_absmax = float(max(self._amax))
            self.last_denorm = float(sum(self._dn) / len(self._dn))
        if self._sp:
            self.last_span = float(sum(self._sp) / len(self._sp))
            self.last_gap = float(sum(self._gp) / len(self._gp))
        self._u, self._p, self._s = [], [], []
        self._amin, self._amax, self._dn = [], [], []
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "z": round(float(self.z), 3),
                "segments": round(self.last_segments, 2),
                "absmin": self.last_absmin,
                "absmax": self.last_absmax,
                "denorm": self.last_denorm,
                "span": round(self.last_span, 1),
                "gap": round(self.last_gap, 2)}



class SparseSSM(nn.Module):
    """对角状态空间模型 + 块轮转稀疏 hidden 更新（§4ar）。

    与 Clockwork/Zoneout/Skip/Delta/suRNN 的区别：那些都改**非线性 RNN** 的
    「更新哪些神经元」；这里是**线性递推** `h_t = A·h_{t-1} + B·x_t`，
    没有 tanh、没有阈值、没有门控。
    """

    fam = "ssm"

    def __init__(self, n_in, H, K=16, decay=0.9, f_target=None):
        super().__init__()
        self.H, self.K = H, int(K)
        self.block = max(1, H // int(K))
        self.logA = nn.Parameter(torch.full((H,), math.log(decay)))
        self.B = nn.Linear(n_in, H)
        self.last_frac = float(self.block) / H
        self.last_pair = self.last_frac

    def forward(self, x):
        Bn, T, _ = x.shape
        A = torch.exp(self.logA)
        h = torch.zeros(Bn, self.H, device=x.device)
        out = []
        blk = self.block
        for t in range(T):
            lo = (t % self.K) * blk
            hi = min(self.H, lo + blk)
            new = A * h + self.B(x[:, t])
            h = torch.cat([h[:, :lo], new[:, lo:hi], h[:, hi:]], dim=1)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4), "pair_rate": round(self.last_pair, 5),
                "z": 0.0, "segments": 0.0}


class HalfHiddenRNN(DenseRNN):
    """低精度 hidden 存储：每步把 h 截到 fp16 再转回（§4ar 的第二个候选）。

    目的是把「换数值格式能不能省时间」这个预期钉死。CPU 上 fp16 没有专用算力。
    """

    fam = "rnn"

    def forward(self, x):
        Bn, T, _ = x.shape
        u = torch.zeros(Bn, self.H, device=x.device)
        h = torch.zeros(Bn, self.H, device=x.device)
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            u = u + h @ self.W.t()
            h = torch.tanh(u)
            h = h.half().float()
            out.append(h)
        return out


class EventCyclicRNN(nn.Module):
    """静态分块轮转：每步只更新 H/K 个神经元，块号按 t 轮转（§4x）。

    动机：eventt/eventm 的每一分钱都在「动态选择」上——阈值、nonzero、gather。
    §4u 量过，10 线程下每个小算子要付一次毫秒级 fork-join，
    所以动态选择的那十来个算子就是 sparsity tax 的全部来源。
    这里把选择换成**静态的**：块边界在 __init__ 时就定好，每步只取一段连续切片，
    没有阈值、没有 nonzero、没有 gather、没有任何数据相关的形状。

    代价是它不是自适应的：哪些神经元被更新由 t % K 决定，与激活大小无关。
    所以它不能叫 event-driven，只能叫块循环稀疏——正好用来当「自适应选择的代价」的对照。
    """

    fam = "event"

    def set_k(self, k):
        """训练中途换 K：block 要一起改，否则轮转覆盖不全。"""
        self.K = int(k)
        self.block = max(1, self.H // self.K)
        self.last_frac = float(self.block) / self.H
        self.last_pair = float(self.block) / self.H

    def __init__(self, n_in, H, lam=0.8, decay=0.9, K=8, f_target=None, phase=0):
        super().__init__()
        self.H, self.lam, self.decay, self.K = H, lam, decay, int(K)
        self.phase = int(phase)
        self.block = max(1, H // self.K)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        # union = 每步被选中的列占 H 的比例（不是跨步累计）
        self.last_frac = float(self.block) / H
        self.last_pair = float(self.block) / H

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            B = x[0].shape[0]
            T = len(x)
            dev = x[0].device
            _get = lambda t: x[t]
        else:
            B, T, _ = x.shape
            dev = x.device
            _get = lambda t: x[:, t]
        u = torch.zeros(B, self.H, device=dev)
        h = torch.zeros(B, self.H, device=dev)
        out = []
        blk = self.block
        for t in range(T):
            lo = ((t + self.phase) % self.K) * blk
            hi = min(self.H, lo + blk)
            u = self.lam * u + self.W_in(_get(t))
            u = u + h[:, lo:hi] @ self.W[:, lo:hi].t()   # 只乘 blk 列
            new = torch.tanh(u)
            h = torch.cat([h[:, :lo], new[:, lo:hi], h[:, hi:]], dim=1)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "z": 0.0, "segments": 0.0}


class ReluEventCyclicRNN(EventCyclicRNN):
    """块轮转稀疏 + ReLU 激活（§4aw 的激活×覆盖率面）。"""

    fam = "event"

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            Bn = x[0].shape[0]
            T = len(x)
            dev = x[0].device
            _get = lambda t: x[t]
        else:
            Bn, T, _ = x.shape
            dev = x.device
            _get = lambda t: x[:, t]
        u = torch.zeros(Bn, self.H, device=dev)
        h = torch.zeros(Bn, self.H, device=dev)
        out = []
        blk = self.block
        for t in range(T):
            lo = ((t + self.phase) % self.K) * blk
            hi = min(self.H, lo + blk)
            u = self.lam * u + self.W_in(_get(t))
            u = u + h[:, lo:hi] @ self.W[:, lo:hi].t()
            new = torch.relu(u)
            h = torch.cat([h[:, :lo], new[:, lo:hi], h[:, hi:]], dim=1)
            out.append(h)
        return out



class ZoneoutRNN(nn.Module):
    """元素级 Zoneout（Krueger et al. 2017）：每个神经元独立以 p 的概率保持旧值。

    对照组：eventc 是「每步固定更新 1/K 的块」，Zoneout 是「每步随机保持 p 的比例」。
    两者更新率可以对齐，但 Zoneout 的掩码是元素级随机的，
    所以它的 matmul 仍然是全量的（无法切片），墙钟上必然更慢。
    这里只用来比精度：若精度相当，则「块结构」没有价值，起作用的只是「部分更新」。
    eval 时用期望 p*h + (1-p)*new（Zoneout 原文做法）。
    """

    fam = "event"

    def __init__(self, n_in, H, lam=0.8, decay=0.9, p=0.9375, f_target=None):
        super().__init__()
        self.H, self.lam, self.decay, self.p = H, lam, decay, float(p)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.last_frac = 1.0 - self.p
        self.last_pair = 1.0 - self.p

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            u = u + h @ self.W.t()
            new = torch.tanh(u)
            if self.training:
                m = (torch.rand(B, self.H, device=x.device) > self.p).float()
                h = h * (1.0 - m) + new * m
            else:
                h = self.p * h + (1.0 - self.p) * new
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": round(1.0 - self.p, 4),
                "pair_rate": round(1.0 - self.p, 5),
                "z": 0.0, "segments": 0.0}


class EventArgmaxBlockRNN(EventCyclicRNN):
    """块级动态选择：每步更新「最紧迫」的那一块（batch 级 argmax）。

    与 eventc 的唯一差别是块号来自 `|u|` 的块均值 argmax，而不是 t % K。
    与 eventt 的差别是选择在**块级**（K 个候选）而不是元素级（B*H 个），
    所以只需要 1 个 argmax + 1 个切片，不需要阈值、分位点、nonzero、gather。
    """

    fam = "event"

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        blk = self.block
        usable = self.H // blk
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            scores = u.abs().view(B, usable, blk).mean(dim=(0, 2))
            b = int(scores.argmax().item())
            lo = b * blk
            hi = min(self.H, lo + blk)
            u = u + h[:, lo:hi] @ self.W[:, lo:hi].t()
            new = torch.tanh(u)
            h = torch.cat([h[:, :lo], new[:, lo:hi], h[:, hi:]], dim=1)
            out.append(h)
        return out


class EventCyclic2Layer(nn.Module):
    """两层块轮转：第二层的相位可以和第一层错开（§4ac）。

    单层的块轮转是 Clockwork RNN（2014）的特例；多层时多了一个自由度——
    两层的「活跃块」是同时对齐还是错开。Clockwork 原文只有单层，没有覆盖这一点。
    phase_gap=0 表示两层同步，K//2 表示错开一半。
    """

    fam = "event"

    def __init__(self, n_in, H, lam=0.8, decay=0.9, K=8, f_target=None, phase_gap=0):
        super().__init__()
        self.l0 = EventCyclicRNN(n_in, H, lam=lam, decay=decay, K=K, phase=0)
        self.l1 = EventCyclicRNN(H, H, lam=lam, decay=decay, K=K, phase=int(phase_gap))
        self.H, self.K = H, int(K)
        self.last_frac = float(max(1, H // int(K))) / H
        self.last_pair = self.last_frac

    def forward(self, x):
        h0 = self.l0(x)
        return self.l1(h0)

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "z": 0.0, "segments": 0.0}


class EventRandBlockRNN(EventCyclicRNN):
    """随机块顺序：每步随机选一块更新，用来判断「周期性」本身有没有用。

    与 EventCyclicRNN 唯一的差别是块号从 t % K 换成随机数。
    若两者精度相同，说明起作用的是「部分更新」（Zoneout 那条线），周期顺序无关；
    若固定顺序更好，说明「周期性」本身是一个独立的因素。
    """

    fam = "event"

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        blk = self.block
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(self.K) * 1000 + 17)
        for t in range(T):
            b = int(torch.randint(0, self.K, (1,), generator=gen).item())
            lo = b * blk
            hi = min(self.H, lo + blk)
            u = self.lam * u + self.W_in(x[:, t])
            u = u + h[:, lo:hi] @ self.W[:, lo:hi].t()
            new = torch.tanh(u)
            h = torch.cat([h[:, :lo], new[:, lo:hi], h[:, hi:]], dim=1)
            out.append(h)
        return out


class EventMeanRNN(EventNormRNN):
    """把 EventNormRNN 的 `.item()` 去掉：z 用 buffer 张量参与运算（§4w）。

    EventNormRNN 只要 9 个算子（无分箱），但每步一次 `self.z.item()` 会打断图；
    EventTensorRNN 没有标量提取，但每步 19 个算子（多出 10 个分箱）。
    这两个缺点从来没有被同时避开过：这里保留 mean+z*std 的 9 个算子，
    把 z 换成 `detach().clone()`，与 eventt 的处理完全一致。
    """

    fam = "event"

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            a = u.abs()
            m = a.mean()
            sd = a.std(unbiased=False)
            z_val = self.z.detach().clone()
            thr = m + z_val * sd
            mask = (a >= thr).float()
            if self.use_ste:
                soft = torch.sigmoid((a - thr) / self.tau)
                msk = soft - soft.detach() + mask
            else:
                msk = mask
            h = h * self.decay * (1.0 - msk) + msk * torch.tanh(u)
            u = u * (1.0 - mask)
            hot = mask.amax(0) > 0
            idx = hot.nonzero().flatten()
            if self.training:
                with torch.no_grad():
                    rate = mask.mean()
                    self.z.add_(self.eta * (rate - self.f_target)).clamp_(0.0, 12.0)
                    self._u.append(int(idx.numel()))
                    self._p.append(float(rate))
            out.append(h)
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p))
        self._u, self._p = [], []
        return out


class EventTensorRNN(nn.Module):
    _u: List[int]
    _p: List[float]
    _s: List[int]
    """与 EventHistRNN 数值同构，但**全程不做 Python 标量提取**（没有 .item()/float()/int()）。

    动机（§4k）：eventh 的 forward 每步有 4 次 `.item()`，`torch.compile` 每次都在
    `lo = float(flat.min().detach())` 处 graph break，二十多个逐元素算子融不进去，
    窄宽度下调度费吃掉全部收益。

    做法：min/max 用 `aminmax` 一次拿；edges 用 arange 现算；分位点用 `gather` 取；
    z 直接用 buffer 张量参与运算。探针用 `record` 开关（默认关），保证默认路径里没有 Python 分支。
    """

    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, tau=0.1,
                 bins=64, use_ste=True, eta=1.0, z_init=2.5, record=False):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target, self.tau, self.bins = f_target, tau, bins
        self.use_ste, self.eta, self.record = use_ste, eta, record
        self.register_buffer("z", torch.tensor(float(z_init)), persistent=False)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.last_frac, self.last_pair = 1.0, 1.0
        self.last_segments = 0.0
        self._u, self._p, self._s = [], [], []

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        out = []
        offs = torch.arange(self.bins + 1, device=x.device, dtype=torch.float32) / self.bins
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            a = u.abs()
            flat = a.flatten()
            n = flat.numel()
            lo, hi = torch.aminmax(flat)
            span = (hi - lo).clamp(min=1e-6)
            edges = lo + span * offs                      # 全程张量，无 .item()
            b = torch.bucketize(flat, edges)
            cnt = torch.bincount(b, minlength=self.bins + 2)[: self.bins + 1]
            cum = torch.cumsum(cnt, 0)
            target = (1.0 - self.f_target) * n
            k = (cum < target).sum().clamp(max=self.bins)
            thr_budget = edges.gather(0, k.long().view(1))  # (1,) 张量
            mask = (a >= thr_budget).float()
            if self.use_ste:
                m = a.mean()
                sd = a.std(unbiased=False)
                z_val = self.z.detach().clone()              # clone 断开版本号，否则 add_ 会让 backward 报错
                thr_soft = m + z_val * sd
                soft = torch.sigmoid((a - thr_soft) / self.tau)
                msk = soft - soft.detach() + mask
                if self.training:
                    with torch.no_grad():
                        self.z.add_(self.eta * (mask.mean() - self.f_target)).clamp_(0.0, 12.0)
            else:
                msk = mask
            h = h * self.decay * (1.0 - msk) + msk * torch.tanh(u)
            u = u * (1.0 - mask)
            hot = mask.amax(0) > 0
            idx = hot.nonzero().flatten()
            if self.record and self.training:
                with torch.no_grad():
                    self._u.append(int(idx.numel()))
                    self._p.append(float(mask.mean()))
                    if idx.numel() > 1:
                        self._s.append(int((idx[1:] - idx[:-1] > 1).sum()) + 1)
                    else:
                        self._s.append(int(idx.numel()))
            out.append(h)
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p))
        if self._s:
            self.last_segments = float(sum(self._s) / len(self._s))
        self._u.clear()
        self._p.clear()
        self._s.clear()
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "z": round(float(self.z), 3),
                "segments": round(self.last_segments, 2)}


class EventLazyThrRNN(EventTensorRNN):
    """阈值惰性更新：每 thr_every 步才重算一次分位点（§4v）。

    动机（§4u）：eventt 一次 forward 有 2298 次 aten 调用（T=120，每步 19 个）。
    10 线程下每个小算子都要付一次毫秒级的 fork-join 唤醒，所以
    「减少每步的算子数」比「减少每个算子的元素数」更有效。
    阈值那套（aminmax → edges → bucketize → bincount → cumsum → gather）每步都算，
    但它只是一个统计量，相邻步之间几乎不变。
    """

    fam = "event"

    def __init__(self, *a, thr_every=4, **kw):
        super().__init__(*a, **kw)
        self.thr_every = int(thr_every)

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        idx = torch.arange(self.H, device=x.device)
        out = []
        offs = torch.arange(self.bins + 1, device=x.device, dtype=torch.float32) / self.bins
        thr = None
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                u = u + h[:, idx] @ self.W[:, idx].t()
            a = u.abs()
            if thr is None or (t % self.thr_every == 0):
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
                mmean = a.mean()
                sd = a.std(unbiased=False)
                z_val = self.z.detach().clone()
                thr_soft = mmean + z_val * sd
                soft = torch.sigmoid((a - thr_soft) / self.tau)
                msk = soft - soft.detach() + mask
                if self.training:
                    with torch.no_grad():
                        self.z.add_(self.eta * (mask.mean() - self.f_target)).clamp_(0.0, 12.0)
            else:
                msk = mask
            h = h * self.decay * (1.0 - msk) + msk * torch.tanh(u)
            u = u * (1.0 - mask)
            hot = mask.amax(0) > 0
            idx = hot.nonzero().flatten()
            if self.record and self.training:
                with torch.no_grad():
                    self._u.append(int(idx.numel()))
                    self._p.append(float(mask.mean()))
                    if idx.numel() > 1:
                        self._s.append(int((idx[1:] - idx[:-1] > 1).sum()) + 1)
                    else:
                        self._s.append(int(idx.numel()))
            out.append(h)
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p))
        if self._s:
            self.last_segments = float(sum(self._s) / len(self._s))
        self._u, self._p, self._s = [], [], []
        return out


def count_params(model, n_in, H, n_classes):
    n = sum(p.numel() for p in model.parameters())
    return n + H * n_classes + n_classes


ARCHS = {
    "dense": DenseRNN,
    "gru": GRUNet,
    "lstm": LSTMNet,
    "blockdiag": BlockDiagRNN,
    "diagssm": DiagSSM,
    "attn": AttnBlock,
    "hopfield": HopfieldMem,
    "delta": DeltaNet,
}


class SignedLogRNN(nn.Module):
    """有符号对数域 hidden 状态（§4bg）：h = s·exp(z)，s∈{±1}。

    §4bf 的 LogDomainRNN 状态恒正（只能加不能减），mqar8 上 0.0708 仍崩。
    这里补回「减」的表达力：递推 h_t = lam·h_{t-1} + W_in(x_t) 全程用
    带符号的 log-magnitude 做加法（同号 logaddexp，异号 log|e^max - e^min|）。
    符号在 forward 里是离散的（detach），幅值与输入走梯度。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.9):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.register_buffer("log_lam", torch.tensor(math.log(float(lam))))

    def forward(self, x):
        B, T, _ = x.shape
        z = torch.full((B, self.H), -30.0, device=x.device)   # log|h|
        s = torch.ones((B, self.H), device=x.device)          # sign(h)
        out = []
        for t in range(T):
            v = self.W_in(x[:, t])
            a_mag = z + self.log_lam
            b_mag = torch.log(v.abs() + 1e-30)
            b_sign = torch.where(v >= 0, torch.ones_like(v), -torch.ones_like(v))
            m = torch.maximum(a_mag, b_mag)
            d = (a_mag - b_mag).abs()
            same = (s * b_sign) > 0
            m_same = m + torch.log1p(torch.exp(-d))
            m_opp = m + torch.log((-torch.expm1(-d)).clamp(min=1e-30))
            z = torch.where(same, m_same, m_opp)
            s_new = torch.where(same, s, torch.where(a_mag >= b_mag, s, b_sign))
            s = s_new.detach()
            out.append(s * torch.exp(z))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SignedLogRecurrentRNN(nn.Module):
    """有符号对数域 + 完整循环权重 W（§4bi）。

    与 §4bg 的 SignedLogRNN 的差别：多了 h@W^T 项。
    h_t = lam·h_{t-1} + W_in x_t + W h_{t-1}
    做法：h 由 s·exp(z) 重建后做正常域 matmul，再加到 lam·h 上时用 signed-log 域加法
    （同号 logaddexp，异号 log|e^max - e^min|），符号 detach。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.9):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.register_buffer("log_lam", torch.tensor(math.log(float(lam))))

    def forward(self, x):
        B, T, _ = x.shape
        z = torch.full((B, self.H), -30.0, device=x.device)
        s = torch.ones((B, self.H), device=x.device)
        out = []
        for t in range(T):
            h = s * torch.exp(z)
            v = self.W_in(x[:, t]) + h @ self.W.t()
            a_mag = z + self.log_lam
            b_mag = torch.log(v.abs() + 1e-30)
            b_sign = torch.where(v >= 0, torch.ones_like(v), -torch.ones_like(v))
            m = torch.maximum(a_mag, b_mag)
            d = (a_mag - b_mag).abs()
            same = (s * b_sign) > 0
            m_same = m + torch.log1p(torch.exp(-d))
            m_opp = m + torch.log((-torch.expm1(-d)).clamp(min=1e-30))
            z = torch.where(same, m_same, m_opp)
            s = torch.where(same, s, torch.where(a_mag >= b_mag, s, b_sign)).detach()
            out.append(s * torch.exp(z))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SelectiveSSM(nn.Module):
    """输入依赖衰减的对角 SSM（§4bk，selective diagonal SSM）。

    与 §4bf 的 ssm@1 同递推 h_t = A·h_{t-1} + B·x_t，但衰减由输入决定：
    eff_t = exp(logA) * sigmoid(W_dec x_t)，落在 (0, exp(logA))。
    """

    fam = "ssm"

    def __init__(self, n_in, H, decay=0.9, f_target=None):
        super().__init__()
        self.H = H
        self.logA = nn.Parameter(torch.full((H,), math.log(float(decay))))
        self.W_in = nn.Linear(n_in, H)
        self.W_dec = nn.Linear(n_in, H)

    def forward(self, x):
        Bn, T, _ = x.shape
        u = self.W_in(x)                                # (Bn, T, H)
        a = torch.exp(self.logA).view(1, 1, self.H)     # base decay
        d = torch.sigmoid(self.W_dec(x))                # input-dependent gate
        eff = a * d                                     # (Bn, T, H) in (0, a)
        h = torch.zeros(Bn, self.H, device=x.device)
        out = []
        for t in range(T):
            h = eff[:, t] * h + u[:, t]
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LowRankRNN(nn.Module):
    """低秩递归权重 RNN（§4bl）：W = U V^T，rank=r。

    与 DenseRNN 同结构同 tanh，只是把 H×H 的 W 换成 H×r 与 r×H 两个因子的乘积。
    """

    fam = "rnn"

    def __init__(self, n_in, H, rank=16, lam=0.8):
        super().__init__()
        self.H, self.lam, self.rank = H, lam, int(rank)
        self.W_in = nn.Linear(n_in, H)
        self.U = nn.Parameter(torch.randn(H, self.rank) * (1.2 / math.sqrt(self.rank)))
        self.V = nn.Parameter(torch.randn(self.rank, H) * (1.0 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            r = h @ self.V.t()
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + r @ self.U.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class StateGateSSM(nn.Module):
    """状态门控 SSM（§4bm）：衰减由 h_{t-1} 决定（state-based gating）。

    h_t = sigmoid(W_g·h_{t-1}) ⊙ h_{t-1} + W_in·x_t
    与 §4bk 的 selssm（输入门控）对照：门看的是状态而不是输入。
    """

    fam = "ssm"

    def __init__(self, n_in, H, decay=0.9, f_target=None):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.W_g = nn.Linear(H, H)

    def forward(self, x):
        Bn, T, _ = x.shape
        h = torch.zeros(Bn, self.H, device=x.device)
        out = []
        for t in range(T):
            g = torch.sigmoid(self.W_g(h))
            h = g * h + self.W_in(x[:, t])
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LagRNN(nn.Module):
    """延迟反馈 RNN（§4bn）：h_t = tanh(lam·h_{t-1} + W_in x_t + W·h_{t-2})。

    与 DenseRNN 同参数量、同激活，只是循环项读两步前的状态（lag=2）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, lam
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)    # h_{t-1}
        hl = torch.zeros(B, self.H, device=x.device)   # h_{t-2}
        out = []
        for t in range(T):
            new = torch.tanh(self.lam * h + self.W_in(x[:, t]) + hl @ self.W.t())
            hl, h = h, new
            out.append(new)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ResetRNN(nn.Module):
    """周期性状态重置 RNN（§4bo）：每 period 步把 h 清零后再做常规更新。

    与 DenseRNN 同参数、同激活，只是每隔 period 步把 hidden 归零一次。
    """

    fam = "rnn"

    def __init__(self, n_in, H, period=4, lam=0.8):
        super().__init__()
        self.H, self.lam, self.period = H, lam, int(period)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            if t > 0 and (t % self.period) == 0:
                h = torch.zeros_like(h)
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ self.W.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class StaggerRNN(nn.Module):
    """交错/异步分组更新 RNN（§4bp）：每步只刷新 H/G 个单元，按 t mod G 轮转。

    与 DenseRNN 同参数量（H×H 的 W 全部使用，每步只用对应 1/G 的行），tanh 激活相同。
    第 t 步只更新组 g = t mod G：h_g = tanh(lam·h_g + (W_in x_t)_g + (h W_g^T))，
    其余组保持上一步的值。是「异步/流水线式逐单元更新」的最简同步模拟。
    """

    fam = "rnn"

    def __init__(self, n_in, H, G=8, lam=0.8):
        super().__init__()
        self.H, self.lam, self.G = H, lam, int(G)
        assert H % self.G == 0
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        gs = self.H // self.G
        for t in range(T):
            g = t % self.G
            a, b = g * gs, (g + 1) * gs
            ug = self.W_in(x[:, t])[:, a:b]
            cand = torch.tanh(self.lam * h[:, a:b] + ug + h @ self.W[a:b].t())
            h = torch.cat([h[:, :a], cand, h[:, b:]], dim=1)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class NormRNN(nn.Module):
    """状态归一化 RNN（§4bq）：每步 tanh 更新后对 hidden 做 RMSNorm。

    h_t = tanh(lam·h_{t-1} + W_in x_t + h Wᵀ)，然后 h_t /= sqrt(mean(h_t^2) + eps) * gain。
    与 DenseRNN 同 W/W_in，多一个 H 维 gain（H 可忽略）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8, eps=1e-5):
        super().__init__()
        self.H, self.lam, self.eps = H, lam, eps
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.gain = nn.Parameter(torch.ones(H))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ self.W.t())
            rms = h.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
            h = h / rms * self.gain
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MulRNN(nn.Module):
    """乘性循环门控 RNN（§4br，mRNN）：h_t = tanh(W_in x_t + h ⊙ (U h))。

    与 DenseRNN 同参数量（W 换成一个 H×H 的 U），只是循环项从 h Wᵀ 换成 h ⊙ (U h)。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, lam
        self.W_in = nn.Linear(n_in, H)
        self.U = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.W_in(x[:, t]) + h * (h @ self.U.t()))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class HebbRNN(nn.Module):
    """Hebbian 快权重 RNN（§4bs）：dense 递归 + 低秩可塑联想记忆。

    M_t = decay·M_{t-1} + eta·(h_{t-1} ⊗ k_t)，k_t = tanh(W_k x_t)，q_t = tanh(W_q x_t)
    y_t = M_t q_t（读取）
    h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} Wᵀ + y_t)
    M 是 H×r 的非参数快权重（随步写、随步衰减），dense 的 W 保持不变。
    """

    fam = "rnn"

    def __init__(self, n_in, H, r=8, lam=0.8, decay=0.9, eta=0.1):
        super().__init__()
        self.H, self.r, self.lam = H, int(r), lam
        self.decay, self.eta = float(decay), float(eta)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.W_k = nn.Linear(n_in, self.r)
        self.W_q = nn.Linear(n_in, self.r)

    def forward(self, x):
        Bn, T, _ = x.shape
        h = torch.zeros(Bn, self.H, device=x.device)
        M = torch.zeros(Bn, self.H, self.r, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            k = torch.tanh(self.W_k(xt))
            q = torch.tanh(self.W_q(xt))
            M = self.decay * M + self.eta * (h.unsqueeze(2) * k.unsqueeze(1))
            y = (M * q.unsqueeze(1)).sum(dim=-1)
            h = torch.tanh(self.lam * h + self.W_in(xt) + h @ self.W.t() + y)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SkewRNN(nn.Module):
    """斜对称循环耦合 RNN（§4bt）：W_skew = (A − Aᵀ)/2，循环变换近似正交（保范数）。

    h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} W_skewᵀ)。
    与 DenseRNN 同参数量（A 是 H×H），只是 W 被约束为斜对称。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, lam
        self.W_in = nn.Linear(n_in, H)
        self.A = nn.Parameter(torch.randn(H, H) * (1.0 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        S = 0.5 * (self.A - self.A.t())
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ S.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class IndRNN(nn.Module):
    """IndRNN（§4bu）：逐单元独立递归 h_t = tanh(u ⊙ h_{t-1} + W_in x_t)，无跨单元 W。

    与 ssm@1 同为「无 W」族：ssm@1 是对角线性递推，IndRNN 在递推外加了 tanh，
    u 是 H 维可学习向量。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.u = nn.Parameter(torch.full((H,), float(lam)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.u * h + self.W_in(x[:, t]))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ReservoirRNN(nn.Module):
    """固定随机循环权重 RNN（§4bv，echo state / reservoir）：W 不训练，只训练 W_in。

    W = 0.7·(A + Aᵀ)/2（对称随机，谱半径约 1，构造时固定）；
    h_t = tanh(W_in x_t + h_{t-1} W)。与 DenseRNN 的差别只在 W 冻结不更新。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H = H
        g = torch.Generator().manual_seed(20261215)
        A = torch.randn(H, H, generator=g) / math.sqrt(H)
        W = 0.7 * 0.5 * (A + A.t())
        self.register_buffer("W", W)
        self.W_in = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.W_in(x[:, t]) + h @ self.W)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class RotSSM(nn.Module):
    """复对角（2×2 旋转+衰减）线性 SSM（§4bw）。

    每两个单元一对：h_t = decay·R(theta)·h_{t-1} + W_in x_t，
    其中 R(theta) 是 2×2 旋转矩阵。等价于复对角线性递推（H/2 个复数状态）。
    """

    fam = "ssm"

    def __init__(self, n_in, H, decay=0.9, lam=None):
        super().__init__()
        assert H % 2 == 0
        self.H = H
        P = H // 2
        self.log_decay = nn.Parameter(torch.full((P,), math.log(float(decay))))
        self.theta = nn.Parameter(torch.empty(P).uniform_(-0.5, 0.5))
        self.W_in = nn.Linear(n_in, H)

    def forward(self, x):
        Bn, T, _ = x.shape
        P = self.H // 2
        u = self.W_in(x)                              # (Bn, T, H)
        h = torch.zeros(Bn, self.H, device=x.device)
        out = []
        for t in range(T):
            dec = torch.exp(self.log_decay)
            c, s_ = torch.cos(self.theta), torch.sin(self.theta)
            h0, h1 = h[:, 0::2], h[:, 1::2]
            r0 = dec * (c * h0 - s_ * h1)
            r1 = dec * (s_ * h0 + c * h1)
            ut = u[:, t]
            u0, u1 = ut[:, 0::2], ut[:, 1::2]
            h = torch.stack([r0 + u0, r1 + u1], dim=-1).reshape(Bn, self.H)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ICGateRNN(nn.Module):
    """输入条件逐单元递归门 RNN（§4bx）。

    h_t = tanh(W_in x_t + g_t ⊙ (h_{t-1} Wᵀ))，g_t = sigmoid(W_g x_t) ∈ (0,1)^H。
    门由当前输入决定、逐单元调制循环通路（对比 §4bk selssm：那里的门调制对角衰减）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.W_g = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            g = torch.sigmoid(self.W_g(xt))
            h = torch.tanh(self.W_in(xt) + g * (h @ self.W.t()))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class HomeoRNN(nn.Module):
    """稳态可塑性 / 自适应阈值 RNN（§4by）：做一个逐单元慢均值高通。

    h_t = tanh(W_in x_t + (h_{t-1} − θ_{t-1}) Wᵀ)
    θ_t = (1−β)·θ_{t-1} + β·h_t      （β = 0.2，逐单元）
    out_t = h_t − θ_t
    与 DenseRNN 同参数量（没有新增参数），差别只在减去慢均值。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8, beta=0.2):
        super().__init__()
        self.H, self.beta = H, float(beta)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        th = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.W_in(x[:, t]) + (h - th) @ self.W.t())
            th = (1.0 - self.beta) * th + self.beta * h
            out.append(h - th)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ResRNN(nn.Module):
    """残差循环 RNN（§4bz）：h_t = lam·h_{t-1} + tanh(W_in x_t + h_{t-1} Wᵀ)。

    与 DenseRNN 同参数量，但恒等（衰减 0.9）通路绕过 tanh，形成线性记忆 + 非线性残差。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.9):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = self.lam * h + torch.tanh(self.W_in(x[:, t]) + h @ self.W.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SpecRNN(nn.Module):
    """谱归一化密集 RNN（§4ca）：W_eff = radius·W / σ(W)（幂迭代估谱范数，σ 截断梯度）。

    与 DenseRNN 同参数量；每步只是把 W 缩放到谱范数 ≈ radius=0.95，防止训练把 W 推大。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8, radius=0.95, iters=5):
        super().__init__()
        self.H, self.lam = H, lam
        self.radius, self.iters = float(radius), int(iters)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        g = torch.Generator().manual_seed(12345)
        v0 = torch.randn(H, 1, generator=g)
        self.register_buffer("v0", v0 / v0.norm())

    def forward(self, x):
        W = self.W
        v = self.v0
        with torch.no_grad():
            for _ in range(self.iters):
                u = W @ v
                v = u / (u.norm() + 1e-8)
            sigma = float((W @ v).norm())
        Weff = W * (self.radius / max(sigma, 1e-6))
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ Weff.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class PermRNN(nn.Module):
    """置换混合 RNN（§4cb）：每步把 hidden 按固定随机置换重排后再进稠密循环。

    h_t = tanh(lam·h_{t-1} + W_in x_t + P(h_{t-1}) Wᵀ)，P 是固定随机置换（Shuffling RNN 的最简形式）。
    与 DenseRNN 同参数量（1148928），只多一次索引重排。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        g = torch.Generator().manual_seed(777)
        self.register_buffer("perm", torch.randperm(H, generator=g))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            hp = h[:, self.perm]
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + hp @ self.W.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class KWTARNN(nn.Module):
    """k-WTA 稀疏激活 RNN（§4cc）：每步 tanh 更新后只保留绝对值最大的 k 个单元，其余置零。

    h_cand = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} Wᵀ)；
    h_t 只保留 |h_cand| 的 top-k（每样本），其余 = 0。与 DenseRNN 同参数量。
    """

    fam = "rnn"

    def __init__(self, n_in, H, K=64, lam=0.8):
        super().__init__()
        self.H, self.K, self.lam = H, int(K), float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            cand = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ self.W.t())
            if 0 < self.K < self.H:
                idx = cand.abs().topk(self.K, dim=1).indices
                mask = torch.zeros_like(cand)
                mask.scatter_(1, idx, 1.0)
                h = cand * mask
            else:
                h = cand
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class HouseRNN(nn.Module):
    """输入条件 Householder 反射 RNN（§4cd）。

    a_t = W_a x_t，R_t = I − 2 a_t a_tᵀ / ||a_t||²（正交反射），
    h_t = tanh(lam·h_{t-1} + W_in x_t + R_t h_{t-1})。
    没有 H×H 参数，只有两个 n_in→H 线性层；R_t 保范数、由输入决定。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.W_a = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            a = self.W_a(xt)
            denom = (a * a).sum(-1, keepdim=True) + 1e-6
            coef = 2.0 * (h * a).sum(-1, keepdim=True) / denom
            rh = h - coef * a
            h = torch.tanh(self.lam * h + self.W_in(xt) + rh)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LinRNN(nn.Module):
    """全线性循环 RNN（§4ce）：h_t = lam·(h_{t-1} Wᵀ) + W_in x_t（无 tanh、无门控）。

    与 DenseRNN 同参数量（W + W_in）；W 用 0.5/√H 的稳定初始化（谱半径 ≈ 1，乘 lam=0.85 后收缩）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.85):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (0.5 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = self.lam * (h @ self.W.t()) + self.W_in(x[:, t])
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class QuadSSM(nn.Module):
    """对角二次（非线性）SSM（§4cf）：h_t = A·h_{t-1} + q·h_{t-1}² + W_in x_t（逐元素）。

    与 §4bf 的 ssm@1 同为无 W 对角递推，只多一个可学习二次项系数 q（初值 0.01）。
    """

    fam = "ssm"

    def __init__(self, n_in, H, decay=0.9):
        super().__init__()
        self.H = H
        self.logA = nn.Parameter(torch.full((H,), math.log(float(decay))))
        self.q = nn.Parameter(torch.full((H,), 0.01))
        self.W_in = nn.Linear(n_in, H)

    def forward(self, x):
        Bn, T, _ = x.shape
        A = torch.exp(self.logA)
        h = torch.zeros(Bn, self.H, device=x.device)
        out = []
        for t in range(T):
            h = A * h + self.q * h * h + self.W_in(x[:, t])
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ILRRNN(nn.Module):
    """输入条件低秩转移 RNN（§4cg）：W_t = W0 + a_t b_tᵀ/||b_t||（rank-1，由输入决定）。

    a_t = W_a x_t，b_t = W_b x_t，b̂ = b/||b||；
    h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} W0ᵀ + (h_{t-1}·b̂) a_t)。
    与 DenseRNN 相比多 W_a、W_b 两个 n_in→H 线性。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.W_a = nn.Linear(n_in, H)
        self.W_b = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            a = self.W_a(xt)
            b = self.W_b(xt)
            bn = b / (b.norm(dim=-1, keepdim=True) + 1e-6)
            coef = (h * bn).sum(-1, keepdim=True)
            h = torch.tanh(self.lam * h + self.W_in(xt) + h @ self.W.t() + coef * a)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class FacRNN(nn.Module):
    """因子化深度转移 RNN（§4ch）：h_t = tanh(W_in x_t + W_b tanh(W_a h_{t-1}))，秩 r=64。

    循环转移从单层 tanh(H→H) 变成 H→r→H 两层（中间夹 tanh），W_a (H×r) + W_b (r×H)，
    参数量远小于 H×H；是 deep transition RNN 的低秩形式。
    """

    fam = "rnn"

    def __init__(self, n_in, H, r=64, lam=None):
        super().__init__()
        self.H, self.r = H, int(r)
        self.W_in = nn.Linear(n_in, H)
        self.W_a = nn.Linear(H, self.r)
        self.W_b = nn.Linear(self.r, H)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.W_in(x[:, t]) + self.W_b(torch.tanh(self.W_a(h))))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SelWriteSSM(nn.Module):
    """输入条件写门对角 SSM（§4ci）：h_t = A·h_{t-1} + g_t ⊙ (W_in x_t)，g_t = sigmoid(W_g x_t)。

    与 ssm@1 同递推，只多一个输入写门；与 §4bk 的 selssm（门在衰减上）互补：门在写入上。
    """

    fam = "ssm"

    def __init__(self, n_in, H, decay=0.9):
        super().__init__()
        self.H = H
        self.logA = nn.Parameter(torch.full((H,), math.log(float(decay))))
        self.W_in = nn.Linear(n_in, H)
        self.W_g = nn.Linear(n_in, H)

    def forward(self, x):
        Bn, T, _ = x.shape
        A = torch.exp(self.logA)
        h = torch.zeros(Bn, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            g = torch.sigmoid(self.W_g(xt))
            h = A * h + g * self.W_in(xt)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class DPLRSSM(nn.Module):
    """对角+低秩（DPLR）SSM（§4cj）：A = diag(d) + U Vᵀ（rank r=8）。

    h_t = d ⊙ h_{t-1} + U (V h_{t-1}) + W_in x_t，等价于 A = diag(d) + U Vᵀ 的线性递推。
    """

    fam = "ssm"

    def __init__(self, n_in, H, r=8, decay=0.9):
        super().__init__()
        self.H, self.r = H, int(r)
        self.logd = nn.Parameter(torch.full((H,), math.log(float(decay))))
        self.U = nn.Parameter(torch.randn(H, self.r) * (0.5 / math.sqrt(self.r)))
        self.V = nn.Parameter(torch.randn(self.r, H) * (0.5 / math.sqrt(H)))
        self.W_in = nn.Linear(n_in, H)

    def forward(self, x):
        Bn, T, _ = x.shape
        d = torch.exp(self.logd)
        h = torch.zeros(Bn, self.H, device=x.device)
        out = []
        for t in range(T):
            h = d * h + (h @ self.V.t()) @ self.U.t() + self.W_in(x[:, t])
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class DualSSM(nn.Module):
    """双时间尺度对角 SSM（§4ck）：前一半单元快衰减 0.5、后一半慢衰减 0.99。

    h_t = A·h_{t-1} + W_in x_t；logA 可学习，初始化为两段（快/慢各 H/2）。
    与 ssm@1 同参数量，只换初始时间尺度分布。
    """

    fam = "ssm"

    def __init__(self, n_in, H, decay=0.9, lam=None):
        super().__init__()
        self.H = H
        half = H // 2
        init = torch.cat([torch.full((half,), math.log(0.5)),
                          torch.full((H - half,), math.log(0.99))])
        self.logA = nn.Parameter(init)
        self.W_in = nn.Linear(n_in, H)

    def forward(self, x):
        Bn, T, _ = x.shape
        A = torch.exp(self.logA)
        h = torch.zeros(Bn, self.H, device=x.device)
        out = []
        for t in range(T):
            h = A * h + self.W_in(x[:, t])
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class PreNormRNN(nn.Module):
    """预激活 LayerNorm RNN（§4cl）：先把循环+输入的和做 LayerNorm，再进 tanh。

    a_t = lam·h_{t-1} + W_in x_t + h_{t-1} Wᵀ；a_hat = LayerNorm(a_t；逐样本对 H 求均值方差)；
    h_t = tanh(a_hat)（gamma=1、beta=0 初始化，可学习）。与 §4bq 的后置 RMSNorm 对照。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.gain = nn.Parameter(torch.ones(H))
        self.bias = nn.Parameter(torch.zeros(H))
        self.eps = 1e-5

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            a = self.lam * h + self.W_in(x[:, t]) + h @ self.W.t()
            mu = a.mean(dim=-1, keepdim=True)
            var = ((a - mu) ** 2).mean(dim=-1, keepdim=True)
            a = (a - mu) / torch.sqrt(var + self.eps) * self.gain + self.bias
            h = torch.tanh(a)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class BinWRNN(nn.Module):
    """二值权重 RNN（§4cm）：前向权重为 ±1（逐层乘 abs-mean 缩放），反向用 STE 直通。

    W_q = sign(W)·mean(|W|)，前向用 W_q，梯度直通到 W；W_in 的权重同样二值化（bias 保持浮点）。
    与 DenseRNN 同结构同参数量，只是前向权重被二值化。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    @staticmethod
    def _bin(W):
        s = W.abs().mean()
        Q = W.sign() * s
        return W + (Q - W).detach()

    def forward(self, x):
        B, T, _ = x.shape
        Wq = self._bin(self.W)
        Wiq = self._bin(self.W_in.weight)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            u = torch.nn.functional.linear(x[:, t], Wiq, self.W_in.bias)
            h = torch.tanh(self.lam * h + u + h @ Wq.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LTCNet(nn.Module):
    """液体时间常数（LTC）/ 连续时间 Euler 离散 RNN（§4cn）。

    h_t = h_{t-1} + (1/τ) · (−h_{t-1} + tanh(W_in x_t + h_{t-1} Wᵀ))，τ = softplus(tau_p) 逐单元可学习
    （初值 2.0）；dt 取 1。与 DenseRNN 同参数量 + H 个 τ 参数。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        inv_sp2 = math.log(math.exp(2.0) - 1.0)
        self.tau_p = nn.Parameter(torch.full((H,), inv_sp2))

    def forward(self, x):
        B, T, _ = x.shape
        inv_tau = 1.0 / torch.nn.functional.softplus(self.tau_p)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            cand = torch.tanh(self.W_in(x[:, t]) + h @ self.W.t())
            h = h + inv_tau * (-h + cand)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class GatedDeltaNet(nn.Module):
    """门控 Delta 规则低秩记忆（§4co）：每样本一块 d×d（d=64）快权重 S。

    q,k,v,g = 投影(x_t)（d 维），g = sigmoid(W_g x_t)；
    recall = Sᵀ k_t；S_t = g ⊙ S_{t-1} + β·k_t (v_t − recall)ᵀ；o_t = S_tᵀ q_t；
    h_t = tanh(W_in x_t + W_o o_t)（H 维读出）。Δ 规则 + 逐维衰减门。
    """

    fam = "mem"

    def __init__(self, n_in, H, d=64, beta=0.5):
        super().__init__()
        self.H, self.d, self.beta = H, int(d), float(beta)
        self.W_in = nn.Linear(n_in, H)
        self.W_q = nn.Linear(n_in, self.d)
        self.W_k = nn.Linear(n_in, self.d)
        self.W_v = nn.Linear(n_in, self.d)
        self.W_g = nn.Linear(n_in, self.d)
        self.W_o = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        S = torch.zeros(B, self.d, self.d, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            q = torch.tanh(self.W_q(xt))
            k = torch.tanh(self.W_k(xt))
            v = self.W_v(xt)
            g = torch.sigmoid(self.W_g(xt))
            recall = torch.einsum("bik,bi->bk", S, k)
            S = g.unsqueeze(1) * S + self.beta * k.unsqueeze(2) * (v - recall).unsqueeze(1)
            o = torch.einsum("bik,bi->bk", S, q)
            h = torch.tanh(self.W_in(xt) + self.W_o(o))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SlotMemRNN(nn.Module):
    """槽记忆 RNN（§4cp）：K=16 个 d=64 的显式槽（共 1024），按输入 query 的 softmax 注意力读写。

    q_t = W_q x_t，logits_k = S_k·q_t/√d，w = softmax(logits)；
    S_k ← S_k + w_k·β·(tanh(W_v x_t) − S_k)；r_t = Σ_k w_k S_k；
    h_t = tanh(W_in x_t + W_o r_t)（H 维读出）。
    """

    fam = "mem"

    def __init__(self, n_in, H, K=16, d=64, beta=0.5):
        super().__init__()
        self.H, self.K, self.d, self.beta = H, int(K), int(d), float(beta)
        self.W_in = nn.Linear(n_in, H)
        self.W_q = nn.Linear(n_in, self.d)
        self.W_v = nn.Linear(n_in, self.d)
        self.W_o = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        S = torch.zeros(B, self.K, self.d, device=x.device)
        scale = 1.0 / math.sqrt(self.d)
        out = []
        for t in range(T):
            xt = x[:, t]
            q = self.W_q(xt)
            logits = torch.einsum("bkd,bd->bk", S, q) * scale
            w = torch.softmax(logits, dim=-1)
            v = torch.tanh(self.W_v(xt))
            S = S + w.unsqueeze(-1) * self.beta * (v.unsqueeze(1) - S)
            r = torch.einsum("bk,bkd->bd", w, S)
            h = torch.tanh(self.W_in(xt) + self.W_o(r))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class PosRNN(nn.Module):
    """位置时钟 RNN（§4cq）：每步加一个可学习的位置嵌入 p_t（T_max=64）。

    h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} Wᵀ + p_{min(t, T_max−1)})。
    与 DenseRNN 同结构，多一个 T_max×H 的位置嵌入表。
    """

    fam = "rnn"

    def __init__(self, n_in, H, T_max=64, lam=0.8):
        super().__init__()
        self.H, self.lam, self.T_max = H, float(lam), int(T_max)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.pos = nn.Parameter(torch.randn(self.T_max, H) * 0.1)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            p = self.pos[min(t, self.T_max - 1)]
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ self.W.t() + p)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MHSSM(nn.Module):
    """多头/分组对角 SSM（§4cr）：H 分成 G 个头，头内对角衰减 + 头间可学习混合 M（G×G，逐通道共用）。

    h_{g,j} ← decay_{g,j}·h_{g,j} + Σ_{g'} M[g,g']·h_{g',j} + (W_in x)_{g,j}；
    即转移 = diag(decay) + M ⊗ I_d（Kronecker 结构，非对角但 O(H·G)）。
    """

    fam = "ssm"

    def __init__(self, n_in, H, G=4, decay=0.9):
        super().__init__()
        assert H % G == 0
        self.H, self.G, self.d = H, int(G), H // int(G)
        self.logA = nn.Parameter(torch.full((H,), math.log(float(decay))))
        self.M = nn.Parameter(torch.randn(self.G, self.G) * 0.1)
        self.W_in = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        dec = torch.exp(self.logA).view(1, self.G, self.d)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            hv = h.view(B, self.G, self.d)
            mix = torch.einsum("hg,bgd->bhd", self.M, hv)
            hv = dec * hv + mix + self.W_in(x[:, t]).view(B, self.G, self.d)
            h = hv.reshape(B, self.H)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class RecDropRNN(nn.Module):
    """循环 dropout RNN（§4cs）：训练时对 hidden 施加跨时间共享掩码的 dropout（p=0.1），eval 关闭。

    h_t = tanh(lam·h_{t-1} + W_in x_t + (h_{t-1} ⊙ mask) Wᵀ)，mask = Bernoulli(1−p)/(1−p)，每条样本一个掩码、全 T 共享。
    与 DenseRNN 同参数量（1148928）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, p=0.1, lam=0.8):
        super().__init__()
        self.H, self.lam, self.p = H, float(lam), float(p)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        mask = None
        if self.training and self.p > 0:
            mask = (torch.rand(B, self.H, device=x.device) >= self.p).float() / (1.0 - self.p)
        out = []
        for t in range(T):
            hp = h if mask is None else h * mask
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + hp @ self.W.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class WNRNN(nn.Module):
    """权重归一化 RNN（§4ct）：W = g·v/||v||_F，W_in 同（Salimans & Kingma 2016）。

    h_t = tanh(lam·h_{t-1} + W_in_norm x_t + h_{t-1} W_normᵀ)；
    g 为标量（初值 = v 的 Frobenius 范数，使初始 W_norm = v）。参数量 = dense + 2 个标量。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, float(lam)
        v = torch.randn(H, H) * (1.2 / math.sqrt(H))
        self.v = nn.Parameter(v)
        self.g = nn.Parameter(v.norm().clone().reshape(1))
        vin = torch.empty(H, n_in).uniform_(-1.0 / math.sqrt(n_in), 1.0 / math.sqrt(n_in))
        self.v_in = nn.Parameter(vin)
        self.g_in = nn.Parameter(vin.norm().clone().reshape(1))
        self.bias = nn.Parameter(torch.zeros(H))

    def forward(self, x):
        B, T, _ = x.shape
        W = self.v * (self.g / (self.v.norm() + 1e-6))
        Wi = self.v_in * (self.g_in / (self.v_in.norm() + 1e-6))
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            u = torch.nn.functional.linear(x[:, t], Wi, self.bias)
            h = torch.tanh(self.lam * h + u + h @ W.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class OrthoRNN(nn.Module):
    """正交初始化 RNN（§4cu）：W 用随机正交矩阵（QR 分解）初始化，训练中不受约束。

    h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} Wᵀ)；与 DenseRNN 同参数量，只换 W 的初始化。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        g = torch.Generator().manual_seed(20261215)
        A = torch.randn(H, H, generator=g)
        Q, R = torch.linalg.qr(A)
        d = torch.sign(torch.diagonal(R))
        d[d == 0] = 1.0
        Q = Q * d.unsqueeze(0)
        self.W = nn.Parameter(Q)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ self.W.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ScalSSM(nn.Module):
    """标量衰减对角 SSM（§4cw）：所有单元共享一个可学习衰减 a（Mamba-2 的 scalar×identity 形式）。

    h_t = a·h_{t-1} + W_in x_t，a = sigmoid(a_logit)（标量，初值 0.9）。
    与 ssm@1 同族，但把 H 个逐单元衰减换成 1 个标量。
    """

    fam = "ssm"

    def __init__(self, n_in, H, decay=0.9):
        super().__init__()
        self.H = H
        d = float(decay)
        self.a_logit = nn.Parameter(torch.tensor(math.log(d / (1.0 - d))))
        self.W_in = nn.Linear(n_in, H)

    def forward(self, x):
        Bn, T, _ = x.shape
        a = torch.sigmoid(self.a_logit)
        h = torch.zeros(Bn, self.H, device=x.device)
        out = []
        for t in range(T):
            h = a * h + self.W_in(x[:, t])
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class IMRNN(nn.Module):
    """输入门控乘性 RNN（§4dc，mRNN 的输入依赖对角转移形式）。

    h_t = tanh(W_in x_t + h_{t-1} ⊙ (W_g x_t))：循环转移是输入决定的逐单元门（无 H×H 的 W）。
    参数量 = 2·(n_in+1)·H（dense 的 ~1/6）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.W_g = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            h = torch.tanh(self.W_in(xt) + h * self.W_g(xt))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class Dense2RNN(nn.Module):
    """两层堆叠稠密 Elman RNN（§4de）：看深度能不能救 mqar8。

    h1_t = tanh(0.8·h1_{t-1} + W_in x_t + h1_{t-1} W1ᵀ)
    h2_t = tanh(0.8·h2_{t-1} + W12 h1_t + h2_{t-1} W2ᵀ)，输出 h2_t。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.W1 = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.W12 = nn.Linear(H, H)
        self.W2 = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h1 = torch.zeros(B, self.H, device=x.device)
        h2 = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h1 = torch.tanh(self.lam * h1 + self.W_in(x[:, t]) + h1 @ self.W1.t())
            h2 = torch.tanh(self.lam * h2 + self.W12(h1) + h2 @ self.W2.t())
            out.append(h2)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SRUNet(nn.Module):
    """简单循环单元（§4df，SRU，Lei et al. 2017）：输入决定的遗忘门，无 recurrent gate。

    f_t = sigmoid(W_f x_t + b_f)；c_t = tanh(W_in x_t)；h_t = f_t ⊙ h_{t-1} + (1−f_t) ⊙ c_t。
    没有 H×H 的 W；参数量 2·(n_in+1)·H。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.W_f = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            f = torch.sigmoid(self.W_f(xt))
            c = torch.tanh(self.W_in(xt))
            h = f * h + (1.0 - f) * c
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MIRNN(nn.Module):
    """乘性积分 RNN（§4dh，Multiplicative Integration，Wu et al. 2016）。

    h_t = tanh((W_in x_t) ⊙ (h_{t-1} Wᵀ) + b)：输入项与循环项做 Hadamard 积而不是相加。
    与 DenseRNN 同参数量 + H 个 bias。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H, bias=False)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.bias = nn.Parameter(torch.zeros(H))
        self.br = nn.Parameter(torch.ones(H))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            a = self.W_in(x[:, t])
            u = h @ self.W.t()
            h = torch.tanh(a * (u + self.br) + self.bias)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MGUNet(nn.Module):
    """最小门控单元（§4dj，MGU，Zhou et al. 2016）：只有一个门 f，遗忘 = 1−f。

    f_t = sigmoid(W_f x_t + U_f h_{t-1})；
    h_t = (1−f_t)⊙h_{t-1} + f_t⊙tanh(W_h x_t + U_h (f_t⊙h_{t-1}) + b_h)。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_f = nn.Linear(n_in, H)
        self.U_f = nn.Linear(H, H, bias=False)
        self.W_h = nn.Linear(n_in, H)
        self.U_h = nn.Linear(H, H, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            f = torch.sigmoid(self.W_f(xt) + self.U_f(h))
            h = (1.0 - f) * h + f * torch.tanh(self.W_h(xt) + self.U_h(f * h))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class RGLRU(nn.Module):
    """Real-Gated Linear Recurrent Unit（§4dk，Griffin，De et al. 2024）：

    a_t = sigmoid(W_a x_t)，i_t = sigmoid(W_i x_t)，c_t = W_in x_t；
    h_t = a_t ⊙ h_{t-1} + sqrt(1 − a_t²) ⊙ (i_t ⊙ c_t)。
    逐单元输入依赖衰减 + 输入门，无 W。参数量 3·(n_in+1)·H。
    """

    fam = "ssm"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.W_a = nn.Linear(n_in, H)
        self.W_i = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            a = torch.sigmoid(self.W_a(xt))
            i = torch.sigmoid(self.W_i(xt))
            c = self.W_in(xt)
            h = a * h + torch.sqrt(torch.clamp(1.0 - a * a, min=1e-6)) * (i * c)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class GLANet(nn.Module):
    """门控线性注意力 / Gated Linear Attention 低秩记忆（§4dl，Yang et al. 2023）：d=64。

    α_t = sigmoid(W_a x_t)（逐 key 通道衰减），q,k,v = 投影(x_t)；
    S_t = diag(α_t)·S_{t-1} + k_t v_tᵀ；o_t = S_tᵀ q_t；h_t = tanh(W_in x_t + W_o o_t)。
    """

    fam = "mem"

    def __init__(self, n_in, H, d=64, lam=None):
        super().__init__()
        self.H, self.d = H, int(d)
        self.W_in = nn.Linear(n_in, H)
        self.W_q = nn.Linear(n_in, self.d)
        self.W_k = nn.Linear(n_in, self.d)
        self.W_v = nn.Linear(n_in, self.d)
        self.W_a = nn.Linear(n_in, self.d)
        self.W_o = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        S = torch.zeros(B, self.d, self.d, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            q = torch.tanh(self.W_q(xt))
            k = torch.tanh(self.W_k(xt))
            v = self.W_v(xt)
            a = torch.sigmoid(self.W_a(xt))
            S = a.unsqueeze(2) * S + k.unsqueeze(2) * v.unsqueeze(1)
            o = torch.einsum("bik,bi->bk", S, q)
            h = torch.tanh(self.W_in(xt) + self.W_o(o))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LTC2Net(nn.Module):
    """输入依赖时间常数的 LTC（§4dm）：inv_tau_t = sigmoid(W_tau x_t)（逐单元，输入决定）。

    cand_t = tanh(W_in x_t + h_{t-1} Wᵀ)；h_t = h_{t-1} + k_t ⊙ (cand_t − h_{t-1})，k_t = sigmoid(W_tau x_t)。
    与 §4cn 的 ltc（静态可学习 τ）对照：这里 τ 随输入变。参数 = dense + (n_in+1)·H。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.W_tau = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            k = torch.sigmoid(self.W_tau(xt))
            cand = torch.tanh(self.W_in(xt) + h @ self.W.t())
            h = h + k * (cand - h)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SelfAttnRNN(nn.Module):
    """自注意力历史读出 RNN（§4dn）：dense Elman 递推 + 对历史 h_1..h_t 的 causal 自注意力读出。

    h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} Wᵀ)；
    scores_{t,s} = h_t·h_s / √H（s ≤ t），c_t = Σ_s softmax(scores)·h_s，out_t = tanh(h_t + c_t)。
    与 DenseRNN 同参数量（没有新增注意力参数）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        hs = []
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ self.W.t())
            hs.append(h)
            Hst = torch.stack(hs, 1)                       # (B, t+1, H)
            scores = torch.einsum("bd,btd->bt", h, Hst) / math.sqrt(self.H)
            w = torch.softmax(scores, dim=-1)
            c = torch.einsum("bt,btd->bd", w, Hst)
            out.append(torch.tanh(h + c))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MambaLite(nn.Module):
    """Mamba 式选择性 SSM 块的最小版（§4do）：因果深度卷积 + 输入依赖衰减 + 输出门。

    u_t = W_in x_t；因果深度 Conv1d(kernel=4) 得 uc_t；
    a_t = sigmoid(W_a x_t)；h_t = a_t⊙h_{t-1} + (1−a_t)⊙uc_t；
    out_t = h_t ⊙ sigmoid(W_z x_t)。
    """

    fam = "ssm"

    def __init__(self, n_in, H, lam=None, k=4):
        super().__init__()
        self.H, self.k = H, int(k)
        self.W_in = nn.Linear(n_in, H)
        self.conv = nn.Conv1d(H, H, self.k, groups=H)
        self.W_a = nn.Linear(n_in, H)
        self.W_z = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        u = self.W_in(x).transpose(1, 2)                       # (B,H,T)
        up = torch.nn.functional.pad(u, (self.k - 1, 0))
        uc = self.conv(up)[:, :, :T].transpose(1, 2)           # (B,T,H)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            a = torch.sigmoid(self.W_a(xt))
            z = torch.sigmoid(self.W_z(xt))
            h = a * h + (1.0 - a) * uc[:, t]
            out.append(h * z)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class CIFGNet(nn.Module):
    """耦合输入-遗忘门 LSTM（§4dp，CIFG，Greff et al. 2017）：输入门 = 1 − 遗忘门。

    f = sigmoid(W_f x + U_f h)；i = 1 − f；g = tanh(W_g x + U_g h)；o = sigmoid(W_o x + U_o h)；
    c_t = f⊙c_{t-1} + i⊙g；h_t = o⊙tanh(c_t)。三个门（普通 LSTM 是四个）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_f = nn.Linear(n_in, H)
        self.U_f = nn.Linear(H, H)
        self.W_g = nn.Linear(n_in, H)
        self.U_g = nn.Linear(H, H)
        self.W_o = nn.Linear(n_in, H)
        self.U_o = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        c = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            f = torch.sigmoid(self.W_f(xt) + self.U_f(h))
            i = 1.0 - f
            g = torch.tanh(self.W_g(xt) + self.U_g(h))
            o = torch.sigmoid(self.W_o(xt) + self.U_o(h))
            c = f * c + i * g
            h = o * torch.tanh(c)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class PeepholeLSTM(nn.Module):
    """窥孔 LSTM（§4dq，Gers & Schmidhuber 2000）：三个门都接 cell state 的对角窥孔。

    i = σ(W_i x + U_i h + p_i⊙c_{t-1})，f = σ(W_f x + U_f h + p_f⊙c_{t-1})，
    g = tanh(W_g x + U_g h)，c_t = f⊙c_{t-1} + i⊙g，o = σ(W_o x + U_o h + p_o⊙c_t)，h_t = o⊙tanh(c_t)。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_i, self.U_i = nn.Linear(n_in, H), nn.Linear(H, H)
        self.W_f, self.U_f = nn.Linear(n_in, H), nn.Linear(H, H)
        self.W_g, self.U_g = nn.Linear(n_in, H), nn.Linear(H, H)
        self.W_o, self.U_o = nn.Linear(n_in, H), nn.Linear(H, H)
        self.p_i = nn.Parameter(torch.zeros(H))
        self.p_f = nn.Parameter(torch.zeros(H))
        self.p_o = nn.Parameter(torch.zeros(H))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        c = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            i = torch.sigmoid(self.W_i(xt) + self.U_i(h) + self.p_i * c)
            f = torch.sigmoid(self.W_f(xt) + self.U_f(h) + self.p_f * c)
            g = torch.tanh(self.W_g(xt) + self.U_g(h))
            c = f * c + i * g
            o = torch.sigmoid(self.W_o(xt) + self.U_o(h) + self.p_o * c)
            h = o * torch.tanh(c)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class DilRNN(nn.Module):
    """扩张循环 RNN（§4dr，dilated recurrence，d=2）：完整循环矩阵作用在 d 步前的状态上。

    h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-d} Wᵀ)（t<d 时 h_{t-d}=0）。
    与 DenseRNN 同参数量（1148928），只是步长从 1 改成 d=2。
    """

    fam = "rnn"

    def __init__(self, n_in, H, d=2, lam=0.8):
        super().__init__()
        self.H, self.lam, self.d = H, float(lam), int(d)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        hist = []
        out = []
        for t in range(T):
            rec = hist[t - self.d] @ self.W.t() if t >= self.d else 0.0
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + rec)
            hist.append(h)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class CausalConvNet(nn.Module):
    """因果扩张卷积网络（§4ds，无递归；WaveNet / PixelRNN 式）：3 层 depthwise 因果卷积 + 逐点线性。

    u = W_in x（H 维），对时间轴做 3 层：depthwise causal Conv1d(k=3, dilation=d∈{1,2,4})
    → tanh → pointwise Linear(H→H)，输出每个 t 的 H 维向量。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.convs = nn.ModuleList([nn.Conv1d(H, H, 3, dilation=d, groups=H) for d in (1, 2, 4)])
        self.pw = nn.ModuleList([nn.Linear(H, H) for _ in range(3)])

    def forward(self, x):
        B, T, _ = x.shape
        u = self.W_in(x).transpose(1, 2)                    # (B,H,T)
        for d, conv, pw in zip((1, 2, 4), self.convs, self.pw):
            up = torch.nn.functional.pad(u, (2 * d, 0))
            c = conv(up)[:, :, :T]
            u = pw(torch.tanh(c.transpose(1, 2))).transpose(1, 2)
        return [u[:, :, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class HighwayRNN(nn.Module):
    """门控残差 / 高速 RNN（§4dt）：h_t = g_t⊙c_t + (1−g_t)⊙h_{t-1}，g_t = sigmoid(W_g x_t)。

    c_t = tanh(W_in x_t + h_{t-1} Wᵀ)；参数量 = dense + (n_in+1)·H。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.W_g = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            g = torch.sigmoid(self.W_g(xt))
            c = torch.tanh(self.W_in(xt) + h @ self.W.t())
            h = g * c + (1.0 - g) * h
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class RHNNet(nn.Module):
    """循环高速网络（§4du，RHN，Zilly et al. 2017）：每步 2 层 highway 转移。

    层 1：g1 = σ(W_g1 x_t + U_g1 h1_{t-1})，h1_t = g1⊙tanh(W_in x_t + U1 h1_{t-1}) + (1−g1)⊙h1_{t-1}；
    层 2：g2 = σ(W_g2 h1_t + U_g2 h2_{t-1})，h2_t = g2⊙tanh(W_12 h1_t + U2 h2_{t-1}) + (1−g2)⊙h2_{t-1}；
    输出 h2_t。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W1 = nn.Linear(n_in, H)
        self.U1 = nn.Linear(H, H, bias=False)
        self.Wg1 = nn.Linear(n_in, H)
        self.Ug1 = nn.Linear(H, H, bias=False)
        self.W2 = nn.Linear(H, H)
        self.U2 = nn.Linear(H, H, bias=False)
        self.Wg2 = nn.Linear(H, H)
        self.Ug2 = nn.Linear(H, H, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        h1 = torch.zeros(B, self.H, device=x.device)
        h2 = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            g1 = torch.sigmoid(self.Wg1(xt) + self.Ug1(h1))
            h1 = g1 * torch.tanh(self.W1(xt) + self.U1(h1)) + (1.0 - g1) * h1
            g2 = torch.sigmoid(self.Wg2(h1) + self.Ug2(h2))
            h2 = g2 * torch.tanh(self.W2(h1) + self.U2(h2)) + (1.0 - g2) * h2
            out.append(h2)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ODERK2(nn.Module):
    """Neural ODE 的 RK2(midpoint) 离散 RNN（§4dv）：每步两个函数评估。

    f(h) = tanh(W_in x_t + h Wᵀ) − h；k1 = f(h)，k2 = f(h + 0.5·dt·k1)，h ← h + dt·k2，dt = 0.5 固定。
    与 DenseRNN 同参数量（1148928）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H, self.dt = H, 0.5
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]

            def f(hh):
                return torch.tanh(self.W_in(xt) + hh @ self.W.t()) - hh

            k1 = f(h)
            k2 = f(h + 0.5 * self.dt * k1)
            h = h + self.dt * k2
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class GatedConvNet(nn.Module):
    """门控因果卷积网络（§4dw，Gated Conv / GTU，Dauphin et al. 2017）：无递归，2 层门控卷积。

    u = W_in x；每层（dilation d∈{1,2}）：
      a = depthwise causal Conv1d(k=3, d)(u)，b = depthwise causal Conv1d(k=3, d)(u)；
      u = tanh(pw_a(a)) ⊙ sigmoid(pw_b(b))（逐点 H→H 线性 + GTU 门）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        ds = (1, 2)
        self.ca = nn.ModuleList([nn.Conv1d(H, H, 3, dilation=d, groups=H) for d in ds])
        self.cb = nn.ModuleList([nn.Conv1d(H, H, 3, dilation=d, groups=H) for d in ds])
        self.pa = nn.ModuleList([nn.Linear(H, H) for _ in ds])
        self.pb = nn.ModuleList([nn.Linear(H, H) for _ in ds])

    def forward(self, x):
        B, T, _ = x.shape
        u = self.W_in(x).transpose(1, 2)
        for d in (1, 2):
            i = 0 if d == 1 else 1
            up = torch.nn.functional.pad(u, (2 * d, 0))
            a = self.ca[i](up)[:, :, :T]
            b = self.cb[i](up)[:, :, :T]
            at = torch.tanh(self.pa[i](a.transpose(1, 2)))
            bt = torch.sigmoid(self.pb[i](b.transpose(1, 2)))
            u = (at * bt).transpose(1, 2)
        return [u[:, :, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ConvRNN(nn.Module):
    """卷积-循环混合 RNN（§4dx）：输入先过因果 depthwise Conv1d(k=3)，再进 dense Elman 递推。

    u = W_in x；uc = 因果 depthwise Conv1d(k=3)(u)；h_t = tanh(lam·h_{t-1} + uc_t + h_{t-1} Wᵀ)。
    与 DenseRNN 同构，多一个 depthwise 卷积（3H+偏置个参数）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.conv = nn.Conv1d(H, H, 3, groups=H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        u = self.W_in(x).transpose(1, 2)
        up = torch.nn.functional.pad(u, (2, 0))
        uc = self.conv(up)[:, :, :T].transpose(1, 2)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + uc[:, t] + h @ self.W.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class QRNN(nn.Module):
    """准循环神经网络（§4dy，QRNN，Bradbury et al. 2017）：因果卷积门 + 逐通道准循环池化。

    u = W_in x；z = tanh(causal depthwise Conv1d_k3(u))，f = σ(...)，o = σ(...)（各一个 k=3 卷积）；
    c_t = f_t⊙c_{t-1} + (1−f_t)⊙z_t；h_t = o_t⊙c_t。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, k=3):
        super().__init__()
        self.H, self.k = H, int(k)
        self.W_in = nn.Linear(n_in, H)
        self.cz = nn.Conv1d(H, H, self.k, groups=H)
        self.cf = nn.Conv1d(H, H, self.k, groups=H)
        self.co = nn.Conv1d(H, H, self.k, groups=H)

    def forward(self, x):
        B, T, _ = x.shape
        u = self.W_in(x).transpose(1, 2)
        up = torch.nn.functional.pad(u, (self.k - 1, 0))
        z = torch.tanh(self.cz(up)[:, :, :T]).transpose(1, 2)
        f = torch.sigmoid(self.cf(up)[:, :, :T]).transpose(1, 2)
        o = torch.sigmoid(self.co(up)[:, :, :T]).transpose(1, 2)
        c = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            c = f[:, t] * c + (1.0 - f[:, t]) * z[:, t]
            out.append(o[:, t] * c)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LiGRUNet(nn.Module):
    """轻量 GRU（§4dz，LiGRU，Ravanelli et al. 2018）：单更新门 + ReLU 候选。

    z = sigmoid(W_z x_t + U_z h_{t-1})，c = relu(W_h x_t + U_h h_{t-1})，
    h_t = z⊙h_{t-1} + (1−z)⊙c（无 reset 门、无 tanh 饱和）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.Wz = nn.Linear(n_in, H)
        self.Uz = nn.Linear(H, H, bias=False)
        self.Wh = nn.Linear(n_in, H)
        self.Uh = nn.Linear(H, H, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            z = torch.sigmoid(self.Wz(xt) + self.Uz(h))
            c = torch.relu(self.Wh(xt) + self.Uh(h))
            h = z * h + (1.0 - z) * c
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class FastGRNN(nn.Module):
    """FastGRNN（§4ea，Kusupati et al. 2018）：单门 + 两个可学习标量 α、β。

    z_t = sigmoid(W_z x_t + U_z h_{t-1})；
    h_t = (α(1−z_t) + β z_t)⊙h_{t-1} + z_t⊙tanh(W x_t + U h_{t-1})；
    α = sigmoid(a_logit)，β = sigmoid(b_logit)（标量，初值 0.5）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.Wz = nn.Linear(n_in, H)
        self.Uz = nn.Linear(H, H, bias=False)
        self.W = nn.Linear(n_in, H)
        self.U = nn.Linear(H, H, bias=False)
        self.a_logit = nn.Parameter(torch.tensor(0.0))
        self.b_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        al = torch.sigmoid(self.a_logit)
        be = torch.sigmoid(self.b_logit)
        out = []
        for t in range(T):
            xt = x[:, t]
            z = torch.sigmoid(self.Wz(xt) + self.Uz(h))
            cand = torch.tanh(self.W(xt) + self.U(h))
            h = (al * (1.0 - z) + be * z) * h + z * cand
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LNLSTM(nn.Module):
    """层归一化 LSTM（§4eb，Ba et al. 2016 §5.2）：四个门的线性之和各自做 LayerNorm。

    gates = W_x x_t + U_h h_{t-1}（4H 维），拆成 4 份各过 LayerNorm(H) 后分别 sigmoid/sigmoid/tanh/sigmoid，
    标准 LSTM cell 更新。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.Wx = nn.Linear(n_in, 4 * H)
        self.Uh = nn.Linear(H, 4 * H, bias=False)
        self.lns = nn.ModuleList([nn.LayerNorm(H) for _ in range(4)])

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        c = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            g = self.Wx(x[:, t]) + self.Uh(h)
            gi, gf, gg, go = g.chunk(4, dim=1)
            i = torch.sigmoid(self.lns[0](gi))
            f = torch.sigmoid(self.lns[1](gf))
            gg = torch.tanh(self.lns[2](gg))
            o = torch.sigmoid(self.lns[3](go))
            c = f * c + i * gg
            h = o * torch.tanh(c)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class BNLSTM(nn.Module):
    """批归一化 LSTM（§4ec，BN-LSTM，Cooijmans et al. 2017）：四个门各自对 W_x x + U_h h 做 BatchNorm1d(H)。

    train 模式用 batch 统计、eval 模式用 running stats（PyTorch BatchNorm1d 默认行为）；标准 LSTM cell 更新。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.Wx = nn.Linear(n_in, 4 * H)
        self.Uh = nn.Linear(H, 4 * H, bias=False)
        self.bns = nn.ModuleList([nn.BatchNorm1d(H) for _ in range(4)])

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        c = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            g = self.Wx(x[:, t]) + self.Uh(h)
            gi, gf, gg, go = g.chunk(4, dim=1)
            i = torch.sigmoid(self.bns[0](gi))
            f = torch.sigmoid(self.bns[1](gf))
            gg = torch.tanh(self.bns[2](gg))
            o = torch.sigmoid(self.bns[3](go))
            c = f * c + i * gg
            h = o * torch.tanh(c)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MLSTMNet(nn.Module):
    """乘性 LSTM（§4ed，mLSTM，Krause et al. 2017）。

    m_t = tanh(W_m x_t) ⊙ tanh(U_m h_{t-1})；
    gates = W_x x_t + W_m2 m_t + U h_{t-1}（4H），拆 4 份进标准 LSTM cell 得 h_t, c_t。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.Wx = nn.Linear(n_in, 4 * H)
        self.Wm2 = nn.Linear(H, 4 * H, bias=False)
        self.U = nn.Linear(H, 4 * H, bias=False)
        self.Wm = nn.Linear(n_in, H)
        self.Um = nn.Linear(H, H, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        c = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            m = torch.tanh(self.Wm(xt)) * torch.tanh(self.Um(h))
            g = self.Wx(xt) + self.Wm2(m) + self.U(h)
            gi, gf, gg, go = g.chunk(4, dim=1)
            i = torch.sigmoid(gi)
            f = torch.sigmoid(gf)
            gg = torch.tanh(gg)
            o = torch.sigmoid(go)
            c = f * c + i * gg
            h = o * torch.tanh(c)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MSGroupRNN(nn.Module):
    """快慢两组递归 RNN（§4ee）：H 分两半，快组每步更新、慢组每 2 步更新一次。

    快组：h_f = tanh(0.8·h_f + W_in_f x_t + h_f W_fᵀ)（每步）；
    慢组：t%2==1 时 h_s = tanh(0.8·h_s + W_in_s x_t + h_s W_sᵀ)，其余步保持；
    输出 concat[h_f, h_s]（H 维）。每组内部稠密、组间无连接（W 参数为 dense 的一半）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.half, self.lam = H, H // 2, float(lam)
        self.W_in_f = nn.Linear(n_in, self.half)
        self.W_in_s = nn.Linear(n_in, self.half)
        self.Wf = nn.Parameter(torch.randn(self.half, self.half) * (1.2 / math.sqrt(self.half)))
        self.Ws = nn.Parameter(torch.randn(self.half, self.half) * (1.2 / math.sqrt(self.half)))

    def forward(self, x):
        B, T, _ = x.shape
        hf = torch.zeros(B, self.half, device=x.device)
        hs = torch.zeros(B, self.half, device=x.device)
        out = []
        for t in range(T):
            hf = torch.tanh(self.lam * hf + self.W_in_f(x[:, t]) + hf @ self.Wf.t())
            if t % 2 == 1:
                hs = torch.tanh(self.lam * hs + self.W_in_s(x[:, t]) + hs @ self.Ws.t())
            out.append(torch.cat([hf, hs], dim=1))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class Quad2RNN(nn.Module):
    """二次稠密 RNN（§4ef，二阶 RNN）：h = tanh(lam·h + W_in x + h W1ᵀ + (h⊙h) W2ᵀ)。

    与 DenseRNN 相比多一个 W2（H×H）作用在逐元素平方的 h 上；参数 2197504（dense 1148928）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8):
        super().__init__()
        self.H, self.lam = H, float(lam)
        self.W_in = nn.Linear(n_in, H)
        self.W1 = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.W2 = nn.Parameter(torch.randn(H, H) * (0.5 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h2 = h * h
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ self.W1.t() + h2 @ self.W2.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LIFRNN(nn.Module):
    """LIF 脉冲 RNN（§4eg）：膜电位 v，脉冲 s = Θ(v − θ)（前向硬阶跃，反向 surrogate sigmoid 斜率 20）。

    v_t = β·v_{t-1} + W_in x_t + s_{t-1} Wᵀ；s_t = STE 阶跃；输出 h_t = s_t（0/1）。
    β=0.8，θ 可学习（初值 0.1）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H, self.beta = H, 0.8
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.theta = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        B, T, _ = x.shape
        v = torch.zeros(B, self.H, device=x.device)
        s = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            v = self.beta * v + self.W_in(x[:, t]) + s @ self.W.t()
            sg = torch.sigmoid(20.0 * (v - self.theta))
            s_hard = (v > self.theta).float()
            s = s_hard + (sg - sg.detach())
            out.append(s)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class NoisyRNN(nn.Module):
    """加噪 RNN（§4eh）：训练时每步对 hidden 加高斯噪声（σ=0.05），eval 关闭。

    h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} Wᵀ)；训练时 h_t ← h_t + 0.05·ε_t。
    与 DenseRNN 同参数量（1148928）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8, sigma=0.05):
        super().__init__()
        self.H, self.lam, self.sigma = H, float(lam), float(sigma)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ self.W.t())
            if self.training and self.sigma > 0:
                h = h + self.sigma * torch.randn_like(h)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class FastRNN(nn.Module):
    """FastRNN（§4ei，Kusupati et al. 2019）：h_t = α·h_{t-1} + β·tanh(W_in x_t + h_{t-1} Wᵀ)。

    α = sigmoid(a_logit)、β = sigmoid(b_logit) 为两个可学习标量（初值 0.5）；参数 = dense + 2。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.a_logit = nn.Parameter(torch.tensor(0.0))
        self.b_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        al = torch.sigmoid(self.a_logit)
        be = torch.sigmoid(self.b_logit)
        out = []
        for t in range(T):
            h = al * h + be * torch.tanh(self.W_in(x[:, t]) + h @ self.W.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class PhasedLSTM(nn.Module):
    """Phased LSTM（§4ej，Neil et al. 2016）：每单元一条相位时钟，时间门 k_t 只在周期内一小段开启。

    tau = softplus(tau_p)（初值 3.0）、s = sigmoid(s_p)（初值随机）、r_on = sigmoid(r_p)（初值 0.4）；
    phi_t = ((t − s·tau) mod tau)/tau；k_t = phi/r_on（phi<r_on）否则 (1−phi)/(1−r_on)；
    c_t = k⊙(f c_{t-1} + i g) + (1−k)⊙c_{t-1}；h_t = k⊙(o tanh c_t) + (1−k)⊙h_{t-1}。
    为适配 T=11 的短序列，tau 初值 3.0、r_on 初值 0.4（论文用于长序列，r_on 通常更小）；三者均可学习。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.Wx = nn.Linear(n_in, 4 * H)
        self.U = nn.Linear(H, 4 * H, bias=False)
        self.tau_p = nn.Parameter(torch.full((H,), 3.0))
        self.r_p = nn.Parameter(torch.full((H,), -0.405))  # sigmoid -> 0.4
        self.s_p = nn.Parameter(torch.rand(H))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        c = torch.zeros(B, self.H, device=x.device)
        tau = torch.nn.functional.softplus(self.tau_p) + 1e-3
        r = torch.sigmoid(self.r_p) * 0.98 + 0.01
        s0 = torch.sigmoid(self.s_p)
        out = []
        for t in range(T):
            phase = torch.remainder(float(t) - s0 * tau, tau) / tau
            k = torch.where(phase < r, phase / r, (1.0 - phase) / (1.0 - r))
            g = self.Wx(x[:, t]) + self.U(h)
            gi, gf, gg, go = g.chunk(4, dim=1)
            i = torch.sigmoid(gi)
            f = torch.sigmoid(gf)
            gg = torch.tanh(gg)
            o = torch.sigmoid(go)
            c_new = f * c + i * gg
            c = k * c_new + (1.0 - k) * c
            h = k * (o * torch.tanh(c)) + (1.0 - k) * h
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class NestedLSTM(nn.Module):
    """嵌套 LSTM（§4ek，Moniz & Krueger 2018 NLSTM）：外层记忆细胞由内层 LSTM 计算。

    外层门：i, f, g, o = σ/σ/tanh/σ(W_x x_t + U h_{t-1})；
    把 concat(f⊙c_{t-1}, i⊙g)（2H 维）作为内层 LSTM 的输入（内层吃自己的 c_in 状态），
    c_t^{outer} = h_t^{inner}；h_t = o ⊙ tanh(c_t^{outer})。输出 h_t。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.Wx = nn.Linear(n_in, 4 * H)
        self.U = nn.Linear(H, 4 * H, bias=False)
        self.Win = nn.Linear(2 * H, 4 * H)
        self.Uin = nn.Linear(H, 4 * H, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        c = torch.zeros(B, self.H, device=x.device)
        cin = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            g = self.Wx(x[:, t]) + self.U(h)
            gi, gf, gg, go = g.chunk(4, dim=1)
            i = torch.sigmoid(gi)
            f = torch.sigmoid(gf)
            gg = torch.tanh(gg)
            o = torch.sigmoid(go)
            inp = torch.cat([f * c, i * gg], dim=1)
            gi_ = self.Win(inp) + self.Uin(cin)
            i_i, f_i, g_i, o_i = gi_.chunk(4, dim=1)
            i_i = torch.sigmoid(i_i)
            f_i = torch.sigmoid(f_i)
            g_i = torch.tanh(g_i)
            o_i = torch.sigmoid(o_i)
            cin = f_i * cin + i_i * g_i
            h_in = o_i * torch.tanh(cin)
            c = h_in
            h = o * torch.tanh(c)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LMUNet(nn.Module):
    """Legendre Memory Unit（§4el，Voelker et al. 2019）：d 维 Legendre 延迟网络 + 门控隐藏态。

    连续 LDN：θ·ṁ = A m + B u，A_ij = (2i+1)·(-1 if i<j else (-1)^(i-j+1))，B_i = (2i+1)(-1)^i；
    用 ZOH 离散（dt=1，θ=10）：Ad = expm(A/θ)，Bd = (A/θ)^-1 (Ad − I)(B/θ)。
    每步：u_t = tanh(x_t e_x + h_{t-1} e_h + m_{t-1} e_m)（标量），
    f_t = σ(x_t W_fi + h_{t-1} W_fh + b_f)（d 维门控写入门），
    m_t = m_{t-1} Adᵀ + f_t·u_t·Bd，
    h_t = tanh(x_t W_in + h_{t-1} W_hᵀ + m_t W_mᵀ)。
    d=16，θ=10。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, order=16, theta=10.0):
        super().__init__()
        self.H, self.d = H, int(order)
        th = float(theta)
        A = torch.zeros(self.d, self.d, dtype=torch.float64)
        B = torch.zeros(self.d, dtype=torch.float64)
        for i in range(self.d):
            for j in range(self.d):
                if i < j:
                    A[i, j] = -(2 * i + 1)
                else:
                    A[i, j] = (2 * i + 1) * ((-1) ** (i - j + 1))
            B[i] = (2 * i + 1) * ((-1) ** i)
        Ac = A / th
        Bc = B / th
        Ad = torch.linalg.matrix_exp(Ac)
        Bd = torch.linalg.solve(Ac, (Ad - torch.eye(self.d, dtype=torch.float64)) @ Bc)
        self.register_buffer("Ad", Ad.float())
        self.register_buffer("Bd", Bd.float())
        self.ex = nn.Linear(n_in, 1, bias=False)
        self.eh = nn.Parameter(torch.randn(H, 1) * (1.0 / math.sqrt(H)))
        self.em = nn.Parameter(torch.zeros(self.d, 1))
        self.Wfi = nn.Linear(n_in, self.d)
        self.Wfh = nn.Linear(H, self.d, bias=False)
        self.bf = nn.Parameter(torch.zeros(self.d))
        self.W_in = nn.Linear(n_in, H)
        self.W_h = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.W_m = nn.Linear(self.d, H, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        m = torch.zeros(B, self.d, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            u = torch.tanh(self.ex(xt) + h @ self.eh + m @ self.em)
            f = torch.sigmoid(self.Wfi(xt) + h @ self.Wfh.weight.t() + self.bf)
            m = m @ self.Ad.t() + f * u * self.Bd
            h = torch.tanh(self.W_in(xt) + h @ self.W_h.t() + self.W_m(m))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class KronRNN(nn.Module):
    """Kronecker 分解循环权重 RNN（§4em，KRU，Jose, Cisse & Fleuret 2018）。

    W = W0 ⊗ W1（H=1024=32×32，两个 32×32 实因子，共 2048 参数替代 H²）；
    (W h) 用两次 32×32 矩阵乘完成：h 视为 32×32 矩阵 H，W h = vec(W0 H W1ᵀ)。
    没有加 soft-unitary 正则（训练脚本无正则钩子，此处只测结构本身）。
    h_t = tanh(lam·h_{t-1} + W_in x_t + W h_{t-1})。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8, side=None):
        super().__init__()
        if side is None:
            side = int(round(math.sqrt(H)))
        self.H, self.lam, self.side = H, float(lam), int(side)
        assert self.side * self.side == H
        self.W_in = nn.Linear(n_in, H)
        sc = math.sqrt(1.2 / self.side)
        self.W0 = nn.Parameter(torch.randn(self.side, self.side) * sc)
        self.W1 = nn.Parameter(torch.randn(self.side, self.side) * sc)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            Hm = h.view(B, self.side, self.side)
            tmp = torch.matmul(self.W0, Hm)
            kh = torch.matmul(tmp, self.W1.t()).reshape(B, self.H)
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + kh)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LipschitzRNN(nn.Module):
    """Lipschitz RNN（§4en，Erichson et al. 2021）：连续时间 ODE ḣ = A h + tanh(W h + U x + b) 的前向 Euler 离散。

    对称-斜对称分解：S_{β,γ} = (1−β)(M + Mᵀ) + β(M − Mᵀ) − γ I（A 用 M_A，W 用 M_W）；
    h_{t} = h_{t-1} + Δt·A h_{t-1} + Δt·tanh(W h_{t-1} + U x_t + b)。
    取 β=0.5、γ=1.0、Δt=0.1；两个 H×H 矩阵（M_A、M_W）→ 参数约 dense 的 2 倍。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, beta=0.5, gamma=1.0, dt=0.1):
        super().__init__()
        self.H, self.beta, self.gamma, self.dt = H, float(beta), float(gamma), float(dt)
        self.MA = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.MW = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.U = nn.Linear(n_in, H)

    def _S(self, M):
        return (1.0 - self.beta) * (M + M.t()) + self.beta * (M - M.t()) - self.gamma * torch.eye(
            self.H, device=M.device, dtype=M.dtype)

    def forward(self, x):
        B, T, _ = x.shape
        A = self._S(self.MA)
        W = self._S(self.MW)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = h + self.dt * (h @ A.t() + torch.tanh(h @ W.t() + self.U(x[:, t])))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SLSTMNet(nn.Module):
    """sLSTM（§4eo，xLSTM，Beck et al. 2024）：指数门 + 归一化状态 + 稳定器 m。

    z_t = tanh(W_z x_t + R_z h_{t-1} + b_z)；
    ĩ_t = W_i x_t + R_i h_{t-1} + b_i（log 输入门），f̃_t = W_f x_t + R_f h_{t-1} + b_f（log 遗忘门），
    õ_t = W_o x_t + R_o h_{t-1} + b_o，o_t = σ(õ_t)；
    稳定器（无梯度）：m_t = max(f̃_t + m_{t-1}, ĩ_t)，i'_t = exp(ĩ_t − m_t)，f'_t = exp(f̃_t + m_{t-1} − m_t)；
    c_t = f'_t⊙c_{t-1} + i'_t⊙z_t，n_t = f'_t⊙n_{t-1} + i'_t，h_t = o_t⊙(c_t / n_t)。
    单头、H 个 cell（向量化，含 hidden-hidden 混合 R_*）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W = nn.Linear(n_in, 4 * H)
        self.R = nn.Linear(H, 4 * H, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        c = torch.zeros(B, self.H, device=x.device)
        n = torch.zeros(B, self.H, device=x.device)
        m = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            g = self.W(x[:, t]) + self.R(h)
            gz, gi, gf, go = g.chunk(4, dim=1)
            z = torch.tanh(gz)
            o = torch.sigmoid(go)
            m_new = torch.maximum(gf + m, gi).detach()
            ip = torch.exp(gi - m_new)
            fp = torch.exp(gf + m - m_new)
            c = fp * c + ip * z
            n = fp * n + ip
            h = o * (c / n)
            m = m_new
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class RWKVNet(nn.Module):
    """RWKV 式 WKV 递归（§4ep，RWKV-4，Peng et al. 2023）。

    每通道标量衰减 w = exp(w_logit) ≥ 0，当前 token 额外偏置 u：
    a_t = e^{−w} a_{t-1} + e^{k_t} v_t，b_t = e^{−w} b_{t-1} + e^{k_t}，
    wkv_t = (a_{t-1} + e^{u+k_t} v_t) / (b_{t-1} + e^{u+k_t})；
    用论文附录 D 的数值安全版（共享指数 p，detach 只作标度）：
    q = max(p_{t-1}, u+k_t)，q' = max(p_{t-1}−w, k_t)，a'_1=v_1，b'_1=1，p_1=k_1。
    h_t = W_o (r_t ⊙ wkv_t)，r_t = W_r x_t，k_t = W_k x_t，v_t = W_v x_t。
    无 token shift、无 channel-mixing 块的极简 time-mixing cell。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.Wr = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.w_logit = nn.Parameter(torch.zeros(H))
        self.u = nn.Parameter(torch.zeros(H))

    def forward(self, x):
        B, T, _ = x.shape
        w = torch.exp(self.w_logit)
        a = None
        b = None
        p = None
        out = []
        for t in range(T):
            xt = x[:, t]
            r = self.Wr(xt)
            k = self.Wk(xt)
            v = self.Wv(xt)
            if p is None:
                wkv = v
                p = k.detach()
                a = v
                b = torch.ones_like(v)
            else:
                q = torch.maximum(p, self.u + k).detach()
                num = torch.exp(p - q) * a + torch.exp(self.u + k - q) * v
                den = torch.exp(p - q) * b + torch.exp(self.u + k - q)
                wkv = num / den
                q2 = torch.maximum(p - w, k).detach()
                a = torch.exp(p - w - q2) * a + torch.exp(k - q2) * v
                b = torch.exp(p - w - q2) * b + torch.exp(k - q2)
                p = q2
            out.append(self.Wo(r * wkv))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MLSTMMatrix(nn.Module):
    """mLSTM（§4eq，xLSTM，Beck et al. 2024）：矩阵记忆 C（d×d 每头）+ 协方差更新 + 指数门。

    每头（heads=8，d=H/8=128；标量门 i、f 每头一个）：
    q = W_q x_t，k = (1/√d) W_k x_t，v = W_v x_t，o = σ(W_o x_t)；
    ĩ = W_i x_t（log 输入门），f = σ(W_f x_t)；
    稳定器（无梯度）m_t = max(log f_t + m_{t-1}, ĩ_t)，i'_t = exp(ĩ_t − m_t)，f'_t = exp(log f_t + m_{t-1} − m_t)；
    C_t = f'_t C_{t-1} + i'_t v_t k_tᵀ，n_t = f'_t n_{t-1} + i'_t k_t；
    h_t = o_t ⊙ C_t q_t / max(|n_tᵀ q_t|, exp(−m_t))。无 hidden-hidden 混合（无记忆混合）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(n_in, H)
        self.Wi = nn.Linear(n_in, self.heads)
        self.Wf = nn.Linear(n_in, self.heads)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        C = torch.zeros(B, hh, dd, dd, device=x.device)
        n = torch.zeros(B, hh, dd, device=x.device)
        m = torch.zeros(B, hh, device=x.device)
        out = []
        scale = 1.0 / math.sqrt(dd)
        for t in range(T):
            xt = x[:, t]
            q = self.Wq(xt).view(B, hh, dd)
            k = (self.Wk(xt) * scale).view(B, hh, dd)
            v = self.Wv(xt).view(B, hh, dd)
            o = torch.sigmoid(self.Wo(xt)).view(B, hh, dd)
            il = self.Wi(xt)
            fl = self.Wf(xt)
            logf = torch.nn.functional.logsigmoid(fl)
            m_new = torch.maximum(logf + m, il).detach()
            fp = torch.exp(logf + m - m_new)
            ip = torch.exp(il - m_new)
            C = fp[..., None, None] * C + ip[..., None, None] * (v[..., :, None] * k[..., None, :])
            n = fp[..., None] * n + ip[..., None] * k
            num = torch.einsum("bhij,bhj->bhi", C, q)
            den = torch.maximum((n * q).sum(-1).abs(), torch.exp(-m_new))
            h = (o * (num / den[..., None])).reshape(B, self.H)
            m = m_new
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class RetentionRNN(nn.Module):
    """多尺度保留（§4er，RetNet，Sun et al. 2023）：按头标量衰减 γ_i = 1 − 2^{−5−i} 的矩阵状态保留。

    16 头、每头 d=64：q,k,v = W_q/W_k/W_v x_t，q 乘 1/√d；
    S_t = γ S_{t-1} + k_t v_tᵀ（d×d 每头），o_t = q_t S_t（拼接 h 头）；
    Y = LayerNorm(o_t)（论文 GroupNorm 的逐样本替代）；h_t = W_o(swish(W_g x_t) ⊙ Y)。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, heads=16):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wg = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.ln = nn.LayerNorm(H)
        g = 1.0 - torch.pow(2.0, torch.tensor(-5.0) - torch.arange(self.heads, dtype=torch.float32))
        self.register_buffer("gamma", g)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        S = torch.zeros(B, hh, dd, dd, device=x.device)
        out = []
        scale = 1.0 / math.sqrt(dd)
        for t in range(T):
            xt = x[:, t]
            q = self.Wq(xt).view(B, hh, dd) * scale
            k = self.Wk(xt).view(B, hh, dd)
            v = self.Wv(xt).view(B, hh, dd)
            S = self.gamma[None, :, None, None] * S + k[..., :, None] * v[..., None, :]
            o = torch.einsum("bhi,bhij->bhj", q, S).reshape(B, self.H)
            y = self.ln(o)
            h = self.Wo(torch.nn.functional.silu(self.Wg(xt)) * y)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class H3RNN(nn.Module):
    """H3 层（§4es，Hungry Hungry Hippos，Fu et al. 2023）：shift SSM + 对角 SSM + 乘性交互。

    简化实现（单层，16 头 d_h=64）：
    Q,K,V = W_Q/W_K/W_V x_t；K 过 shift SSM（A 为移位矩阵、B=e1、C 可学习 → 长度 m=8 的逐通道因果卷积）
    得 K̄；每头外积 K̄^{(h)} V^{(h)T} 过对角 SSM：S_t = λ ⊙ S_{t-1} + outer_t（λ 逐元素可学习，初值 0.9）；
    O^{(h)}_t = Q^{(h)}_t S_t；拼接后乘 W_O。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, heads=16, m=8):
        super().__init__()
        self.H, self.heads, self.m = H, int(heads), int(m)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.c = nn.Parameter(torch.randn(self.m) * 0.5)
        lam_logit = torch.log(torch.tensor(9.0))  # sigmoid -> 0.9
        self.lam_p = nn.Parameter(torch.full((self.heads, self.d, self.d), float(lam_logit)))

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd, mm = self.heads, self.d, self.m
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)
        lam = torch.sigmoid(self.lam_p)
        S = torch.zeros(B, hh, dd, dd, device=x.device)
        out = []
        for t in range(T):
            kb = torch.zeros(B, self.H, device=x.device)
            for j in range(mm):
                if t - j >= 0:
                    kb = kb + self.c[j] * K[:, t - j]
            q = Q[:, t].view(B, hh, dd)
            k = kb.view(B, hh, dd)
            v = V[:, t].view(B, hh, dd)
            outer = k[..., :, None] * v[..., None, :]
            S = lam * S + outer
            o = torch.einsum("bhi,bhij->bhj", q, S).reshape(B, self.H)
            out.append(self.Wo(o))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LinearAttnRNN(nn.Module):
    """线性注意力递归（§4et，Katharopoulos et al. 2020）：φ(x)=elu+1 的核化注意力写成 RNN。

    16 头、每头 d=64：q,k,v = W_q/W_k/W_v x_t，φq = elu(q)+1，φk = elu(k)+1；
    S_t = S_{t-1} + φk_t v_tᵀ（H×H 每头），z_t = z_{t-1} + φk_t；
    o_t = φq_tᵀ S_t / (φq_tᵀ z_t)；拼接各头乘 W_o。无 decay、无门控。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, heads=16):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        S = torch.zeros(B, hh, dd, dd, device=x.device)
        z = torch.zeros(B, hh, dd, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            q = torch.nn.functional.elu(self.Wq(xt).view(B, hh, dd)) + 1.0
            k = torch.nn.functional.elu(self.Wk(xt).view(B, hh, dd)) + 1.0
            v = self.Wv(xt).view(B, hh, dd)
            S = S + k[..., :, None] * v[..., None, :]
            z = z + k
            num = torch.einsum("bhi,bhij->bhj", q, S)
            den = (q * z).sum(-1, keepdim=True) + 1e-6
            o = (num / den).reshape(B, self.H)
            out.append(self.Wo(o))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class HGRUNet(nn.Module):
    """HGRN 的 HGRU token mixer（§4eu，Qin, Yang & Zhong 2023）：带下界的复数值线性递归。

    单层：μ_t = σ(W_μ x_t)，λ_t = γ + (1−γ)⊙μ_t（γ = σ(g_logit) 逐通道下界，初值 0.5）；
    c_t 为复数：Re = SiLU(W_cr x_t)，Im = SiLU(W_ci x_t)；
    h_t = λ_t ⊙ exp(iθ) ⊙ h_{t-1} + (1−λ_t) ⊙ c_t（θ 逐通道可学习，初值 RoPE 式 10000^{−2i/H}）；
    输出 Re(h_t)。参数约 3·n_in·H（无 H×H 矩阵）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.Wmu = nn.Linear(n_in, H)
        self.Wcr = nn.Linear(n_in, H)
        self.Wci = nn.Linear(n_in, H)
        self.g_logit = nn.Parameter(torch.zeros(H))
        self.theta = nn.Parameter(10000.0 ** (-2.0 * torch.arange(H, dtype=torch.float32) / H))

    def forward(self, x):
        B, T, _ = x.shape
        hre = torch.zeros(B, self.H, device=x.device)
        him = torch.zeros(B, self.H, device=x.device)
        gam = torch.sigmoid(self.g_logit)
        cos = torch.cos(self.theta)
        sin = torch.sin(self.theta)
        out = []
        for t in range(T):
            xt = x[:, t]
            mu = torch.sigmoid(self.Wmu(xt))
            lam = gam + (1.0 - gam) * mu
            cre = torch.nn.functional.silu(self.Wcr(xt))
            cim = torch.nn.functional.silu(self.Wci(xt))
            hre_n = lam * (cos * hre - sin * him) + (1.0 - lam) * cre
            him = lam * (sin * hre + cos * him) + (1.0 - lam) * cim
            hre = hre_n
            out.append(hre)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class FoXAttention(nn.Module):
    """Forgetting Transformer（§4ev，FoX，Lin et al. 2025）：带遗忘门的因果 softmax 注意力。

    每头（heads=8，d=128）标量遗忘门 f_t = σ(w_f x_t + b_f)；c_i = Σ_{l≤i} log f_l；
    注意力 logits_ij = q_i·k_j/√d + (c_i − c_j)（j ≤ i，D_ij = log F_ij）；
    O = softmax(QKᵀ/√d + D) V → 拼接各头 → W_o。无位置编码、无 RoPE。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.Wf = nn.Linear(n_in, self.heads)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logf = torch.nn.functional.logsigmoid(self.Wf(x))  # (B,T,hh)
        c = torch.cumsum(logf, dim=1).permute(0, 2, 1)  # (B,hh,T)
        D = c.unsqueeze(-1) - c.unsqueeze(-2)  # (B,hh,T,T), entry [i,j] = c_i - c_j
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd) + D
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask, float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class RoPEAttention(nn.Module):
    """旋转位置编码注意力（§4ew，RoFormer，Su et al. 2021）：q/k 乘旋转矩阵 R^d_{Θ,m}。

    8 头、每头 d=128；θ_i = 10000^{−2i/d}（i=0..d/2−1），位置 m 的角度 m·θ_i；
    相邻对 (2i,2i+1) 旋转：x1' = x1 cos − x2 sin，x2' = x1 sin + x2 cos，对 q、k 同样旋转；
    logits = q̃ k̃ᵀ/√d（因果 mask）→ softmax → V → 拼接各头 → W_o。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.register_buffer("theta", 10000.0 ** (-2.0 * torch.arange(self.d // 2, dtype=torch.float32) / self.d))

    def _rot(self, t, pos):
        # t: (B, T, hh, dd); pos: (T,)
        B, T, hh, dd = t.shape
        x = t.reshape(B, T, hh, dd // 2, 2)
        x1 = x[..., 0]
        x2 = x[..., 1]
        ang = pos[:, None] * self.theta[None, :]  # (T, d/2)
        cos = torch.cos(ang)[None, :, None, :]
        sin = torch.sin(ang)[None, :, None, :]
        r1 = x1 * cos - x2 * sin
        r2 = x1 * sin + x2 * cos
        return torch.stack([r1, r2], dim=-1).reshape(B, T, hh, dd)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        pos = torch.arange(T, dtype=torch.float32, device=x.device)
        q = self._rot(q, pos)
        k = self._rot(k, pos)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask, float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LRUNet(nn.Module):
    """线性循环单元 LRU（§4ex，Orvieto et al. 2023）：复对角线性递归 + 稳定指数参数化 + γ 归一化。

    复状态 x ∈ C^H：λ = exp(−exp(ν_log) + i·exp(θ_log))（|λ|≤1，θ 限制在小相位）；
    x_k = λ ⊙ x_{k-1} + exp(γ_log) ⊙ (B u_k)，B 为复数（Wb_re/Wb_im）；
    y_k = Re(C x_k) = C_re x_re − C_im x_im，再过 LayerNorm；
    ν_log、θ_log、γ_log 逐方向可学习；temp 初值按 Lemma 2：半径 sqrt(u1)（ν=−0.5 log u1）、θ ~ U(0,0.1)、
    γ_log = log sqrt(1−|λ|²)。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, rmax=1.0):
        super().__init__()
        self.H = H
        g = torch.Generator().manual_seed(1234)
        u1 = torch.rand(H, generator=g).clamp(min=1e-4)
        nu = -0.5 * torch.log(u1 * (rmax ** 2))
        self.nu_log = nn.Parameter(torch.log(nu.clamp(min=1e-4)))
        theta = torch.rand(H, generator=g) * 0.1
        self.theta_log = nn.Parameter(torch.log(theta.clamp(min=1e-4)))
        lam_mag = torch.exp(-nu)
        gam = torch.sqrt((1.0 - lam_mag ** 2).clamp(min=1e-4))
        self.gamma_log = nn.Parameter(torch.log(gam))
        self.Wb_re = nn.Linear(n_in, H, bias=False)
        self.Wb_im = nn.Linear(n_in, H, bias=False)
        self.C_re = nn.Linear(H, H, bias=False)
        self.C_im = nn.Linear(H, H, bias=False)
        self.ln = nn.LayerNorm(H)

    def forward(self, x):
        B, T, _ = x.shape
        nu = torch.exp(self.nu_log)
        mag = torch.exp(-nu)
        theta = torch.exp(self.theta_log)
        lr_ = mag * torch.cos(theta)
        li_ = mag * torch.sin(theta)
        g = torch.exp(self.gamma_log)
        xr = torch.zeros(B, self.H, device=x.device)
        xi = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            br = self.Wb_re(xt)
            bi = self.Wb_im(xt)
            xr_n = lr_ * xr - li_ * xi + g * br
            xi_n = lr_ * xi + li_ * xr + g * bi
            xr, xi = xr_n, xi_n
            y = self.C_re(xr) - self.C_im(xi)
            out.append(self.ln(y))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ONLSTMNet(nn.Module):
    """ON-LSTM（§4ey，Shen et al. 2019）：cumax 主门（master forget / input gate）的 LSTM。

    标准门 i,f,o,ĝ 由 W_x x_t + U h_{t-1} 得到；
    主门：f̃ = cumax(W_fm x + U_fm h)（softmax 后 cumsum），ĩ = 1 − cumax(W_im x + U_im h)，
    取 D_m = H/C（C=16，D_m=64）维后 repeat_interleave C 次到 H 维；
    ω = f̃⊙ĩ；f̂ = f⊙ω + (f̃−ω)；î = i⊙ω + (ĩ−ω)；c_t = f̂⊙c_{t-1} + î⊙ĝ；h_t = o⊙tanh(c_t)。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, chunk=16):
        super().__init__()
        self.H, self.C = H, int(chunk)
        self.Dm = H // self.C
        self.Wx = nn.Linear(n_in, 4 * H)
        self.U = nn.Linear(H, 4 * H, bias=False)
        self.Wfm = nn.Linear(n_in, self.Dm)
        self.Ufm = nn.Linear(H, self.Dm, bias=False)
        self.Wim = nn.Linear(n_in, self.Dm)
        self.Uim = nn.Linear(H, self.Dm, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        c = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            g = self.Wx(xt) + self.U(h)
            gi, gf, gg, go = g.chunk(4, dim=1)
            i = torch.sigmoid(gi)
            f = torch.sigmoid(gf)
            gg = torch.tanh(gg)
            o = torch.sigmoid(go)
            fm = torch.cumsum(torch.softmax(self.Wfm(xt) + self.Ufm(h), dim=-1), dim=-1)
            im = 1.0 - torch.cumsum(torch.softmax(self.Wim(xt) + self.Uim(h), dim=-1), dim=-1)
            fm = fm.repeat_interleave(self.C, dim=-1)
            im = im.repeat_interleave(self.C, dim=-1)
            om = fm * im
            fh = f * om + (fm - om)
            ih = i * om + (im - om)
            c = fh * c + ih * gg
            h = o * torch.tanh(c)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class HyenaNet(nn.Module):
    """Hyena 二阶算子（§4ez，Poli et al. 2023）：乘法门控与因果长卷积交替。

    (v, x1, x2) = W_v/W_1/W_2 x_t；z1 = v；z2 = x1 ⊙ (h1 * z1)；y = x2 ⊙ (h2 * z2)；
    * 为逐通道因果卷积，滤波器 h1、h2 ∈ R^{H×K} 直接可学习（K=16，左补零）。
    显式滤波器（非论文的隐式 FFN 滤波）；无输出投影（y 已是 H 维）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, K=16):
        super().__init__()
        self.H, self.K = H, int(K)
        self.Wv = nn.Linear(n_in, H)
        self.W1 = nn.Linear(n_in, H)
        self.W2 = nn.Linear(n_in, H)
        for _l in (self.Wv, self.W1, self.W2):
            nn.init.normal_(_l.weight, 0.0, 0.3)
            nn.init.zeros_(_l.bias)
        self.h1 = nn.Parameter(torch.randn(H, 1, self.K) * (1.0 / math.sqrt(self.K)))
        self.h2 = nn.Parameter(torch.randn(H, 1, self.K) * (1.0 / math.sqrt(self.K)))

    def _conv(self, h, z):
        # z: (B,T,H) -> (B,T,H) 因果 depthwise conv
        B, T, H = z.shape
        zz = z.transpose(1, 2)  # (B,H,T)
        pad = torch.zeros(B, H, self.K - 1, device=z.device)
        zz = torch.cat([pad, zz], dim=2)
        y = torch.nn.functional.conv1d(zz, h, groups=H)  # (B,H,T)
        return y.transpose(1, 2)

    def forward(self, x):
        v = self.Wv(x)
        x1 = self.W1(x)
        x2 = self.W2(x)
        z = self._conv(self.h1, v)
        z = x1 * z
        y = x2 * self._conv(self.h2, z)
        return [y[:, t] for t in range(x.shape[1])]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class CausalGMLP(nn.Module):
    """因果 gMLP（§4fa，Liu et al. 2021）：无注意力的 MLP token mixer + 空间门控单元 SGU。

    Z = gelu(W1 x)（2H 维）拆成 Z1, Z2；v = LayerNorm(Z2)；
    f_sgu 为跨序列维的线性投影（下三角因果 W，T×T，初始近零 + bias 1）：
    s = einsum(B,T,H)×(T,T) 因果 + b，SGU = Z1 ⊙ s；Y = W2(SGU)，输出 y_t。
    Ws 为 64×64 参数、用时切片 T×T；无位置编码、无递归。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, maxT=64):
        super().__init__()
        self.H, self.maxT = H, int(maxT)
        self.W1 = nn.Linear(n_in, 2 * H)
        self.W2 = nn.Linear(H, H)
        self.ln = nn.LayerNorm(H)
        self.Ws = nn.Parameter(torch.randn(self.maxT, self.maxT) * 0.01)
        self.b = nn.Parameter(torch.ones(H))
        self.register_buffer("tril", torch.tril(torch.ones(self.maxT, self.maxT)))

    def forward(self, x):
        B, T, _ = x.shape
        z = torch.nn.functional.gelu(self.W1(x))
        z1, z2 = z.chunk(2, dim=-1)
        v = self.ln(z2)
        W = self.Ws[:T, :T] * self.tril[:T, :T]
        s = torch.einsum("bth,ts->bsh", v, W) + self.b
        y = self.W2(z1 * s)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class CosFormerNet(nn.Module):
    """cosFormer（§4fb，Qin et al. 2022）：ReLU 特征 + 余弦距离重加权的线性注意力（因果）。

    8 头、每头 d=128；q' = ReLU(W_q x_i)，k' = ReLU(W_k x_j)，v = W_v x；
    相似度 S_ij = (q'_i·k'_j) · cos(π/2 · (i−j)/T)（j ≤ i，T 为序列长，M=T），
    行归一化：o_i = Σ_{j≤i} S_ij v_j / Σ_{j≤i} S_ij；拼接各头乘 W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = torch.relu(self.Wq(x)).view(B, T, hh, dd)
        k = torch.relu(self.Wk(x)).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        idx = torch.arange(T, dtype=torch.float32, device=x.device)
        dist = idx[:, None] - idx[None, :]  # i - j
        cosw = torch.cos(math.pi / 2.0 * dist / float(T))
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        sim = torch.einsum("bihd,bjhd->bhij", q, k) * cosw[None, None, :, :]
        sim = sim.masked_fill(~mask[None, None, :, :], 0.0)
        den = sim.sum(-1, keepdim=True) + 1e-6
        att = sim / den
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MogrifierLSTMNet(nn.Module):
    """Mogrifier LSTM（§4fc，Melis et al. 2019）：送入 LSTM 前 x 与 h 交替互相门控 r 轮。

    x^i = 2σ(Q^i h^{i-1}) ⊙ x^{i-2}（奇数 i），h^i = 2σ(R^i x^{i-1}) ⊙ h^{i-2}（偶数 i）；
    x^{-1}=x_t，h^0=h_{t-1}；Q^i: H→n_in，R^i: n_in→H（全秩，非低秩分解）；
    之后标准 LSTM cell：g = W_x x^↑ + U_h h^↑ → i,f,ĝ,o → c,h。r=4（2 轮互相门控）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, r=4):
        super().__init__()
        self.H, self.r, self.n_in = H, int(r), n_in
        self.Wx = nn.Linear(n_in, 4 * H)
        self.Uh = nn.Linear(H, 4 * H, bias=False)
        self.Q = nn.ModuleList([nn.Linear(H, n_in, bias=False) for _ in range((self.r + 1) // 2)])
        self.Rs = nn.ModuleList([nn.Linear(n_in, H, bias=False) for _ in range(self.r // 2)])

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        c = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xl = x[:, t]
            hl = h
            qk = 0
            rk = 0
            for i in range(1, self.r + 1):
                if i % 2 == 1:
                    xl = 2.0 * torch.sigmoid(self.Q[qk](hl)) * xl
                    qk += 1
                else:
                    hl = 2.0 * torch.sigmoid(self.Rs[rk](xl)) * hl
                    rk += 1
            g = self.Wx(xl) + self.Uh(hl)
            gi, gf, gg, go = g.chunk(4, dim=1)
            i_g = torch.sigmoid(gi)
            f_g = torch.sigmoid(gf)
            gg = torch.tanh(gg)
            o_g = torch.sigmoid(go)
            c = f_g * c + i_g * gg
            h = o_g * torch.tanh(c)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class NoisyWeightRNN(nn.Module):
    """权重噪声 RNN（§4fd，Graves 2011 / Graves 2013 §3.4）：训练时每条序列给循环权重加一次高斯噪声。

    每个 forward（一条序列）采样 W_eff = W + σ·ε（ε ~ N(0,1)，σ=0.01，W 的元素 std≈0.0375），整条序列都用 W_eff；
    eval 时 W_eff = W。动力学同 DenseRNN：h_t = tanh(lam·h_{t-1} + W_in x_t + h_{t-1} W_effᵀ)。
    参数同 dense（1148928）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8, sigma=0.01):
        super().__init__()
        self.H, self.lam, self.sigma = H, float(lam), float(sigma)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        if self.training and self.sigma > 0:
            Weff = self.W + self.sigma * torch.randn_like(self.W)
        else:
            Weff = self.W
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ Weff.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class DropConnectRNN(nn.Module):
    """DropConnect RNN（§4fe，Wan et al. 2013；weight-dropped LSTM，Merity et al. 2017）：训练时对循环权重做 dropconnect。

    每个 forward（一条序列）采一次二值掩码：mask ~ Bernoulli(keep)，W_eff = W ⊙ mask / keep（keep=0.5，倒置缩放），
    整条序列共用同一掩码；eval 时 W_eff = W。动力学同 DenseRNN：h_t = tanh(lam·h + W_in x_t + h W_effᵀ)。
    参数同 dense（1148928）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8, drop=0.5):
        super().__init__()
        self.H, self.lam, self.drop = H, float(lam), float(drop)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = (torch.rand_like(self.W) < keep).float() / keep
            Weff = self.W * mask
        else:
            Weff = self.W
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + h @ Weff.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class PerformerNet(nn.Module):
    """Performer / FAVOR+（§4ff，Choromanski et al. 2021）：随机特征线性化 softmax 核的因果注意力。

    8 头、每头 d=128，每头 m=64 个固定随机特征 Ω ~ N(0,1)：
    φ(x) = exp(x Ω − ||x||²/2) / √m（指数上限截断 30 防溢出）；
    S_t = S_{t-1} + φ(k_t) v_tᵀ（m×d 每头），z_t = z_{t-1} + φ(k_t)；
    o_t = φ(q_t)ᵀ S_t / (φ(q_t)ᵀ z_t)；拼接各头乘 W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, m=64):
        super().__init__()
        self.H, self.heads, self.m = H, int(heads), int(m)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        g = torch.Generator().manual_seed(20240)
        om = torch.randn(self.heads, self.d, self.m, generator=g)
        self.register_buffer("omega", om)

    def _phi(self, z):
        # z: (B,T,hh,dd)
        proj = torch.einsum("bthd,hdm->bthm", z, self.omega)
        q2 = 0.5 * (z * z).sum(-1, keepdim=True)
        return torch.exp(torch.clamp(proj - q2, max=30.0)) / math.sqrt(self.m)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd, mm = self.heads, self.d, self.m
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        pq = self._phi(q)
        pk = self._phi(k)
        S = torch.zeros(B, hh, mm, dd, device=x.device)
        z = torch.zeros(B, hh, mm, device=x.device)
        out = []
        for t in range(T):
            S = S + pk[:, t, :, :, None] * v[:, t, :, None, :]
            z = z + pk[:, t]
            num = torch.einsum("bhm,bhmd->bhd", pq[:, t], S)
            den = (pq[:, t] * z).sum(-1, keepdim=True) + 1e-6
            o = (num / den).reshape(B, self.H)
            out.append(self.Wo(o))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class JANETNet(nn.Module):
    """JANET（§4fg，van der Westhuizen & Lasenby 2018）：只有遗忘门的 LSTM，输入与遗忘耦合，无输出门。

    s_t = U_f h_{t-1} + W_f x_t + b_f（b_f 初值 1）；c̃_t = tanh(U_c h_{t-1} + W_c x_t + b_c)；
    c_t = σ(s_t) ⊙ c_{t-1} + (1 − σ(s_t − β)) ⊙ c̃_t（β=1）；h_t = c_t（无输出门、无 tanh）。
    参数 2×(H² + n_in·H + H) ≈ 2.3M。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, beta=1.0):
        super().__init__()
        self.H, self.beta = H, float(beta)
        self.Wf = nn.Linear(n_in, H)
        self.Uf = nn.Linear(H, H, bias=False)
        self.Wc = nn.Linear(n_in, H)
        self.Uc = nn.Linear(H, H, bias=False)
        with torch.no_grad():
            self.Wf.bias.fill_(1.0)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        c = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            s = self.Uf(h) + self.Wf(xt)
            ct = torch.tanh(self.Uc(h) + self.Wc(xt))
            c = torch.sigmoid(s) * c + (1.0 - torch.sigmoid(s - self.beta)) * ct
            h = c
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class AntisymRNN(nn.Module):
    """AntisymmetricRNN（§4fh，Chang et al. 2019）：反称矩阵 ODE 的前向 Euler + 扩散项。

    ODE ḣ = tanh((W_h − W_hᵀ − γI) h + V_h x + b_h)；
    h_t = h_{t-1} + ε·tanh((W_h − W_hᵀ − γI) h_{t-1} + V_h x_t + b_h)，h_0=0。
    W_h 存满、前向乘严格上三角掩码（W_h − W_hᵀ 反称，自由度 n(n−1)/2）；ε=0.1，γ=0.01，σ_w=1。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, eps=0.1, gamma=0.01, sigma_w=1.0):
        super().__init__()
        self.H, self.eps, self.gamma = H, float(eps), float(gamma)
        self.V = nn.Linear(n_in, H)
        self.b = nn.Parameter(torch.zeros(H))
        self.Wh = nn.Parameter(torch.randn(H, H) * (sigma_w / math.sqrt(H)))
        self.register_buffer("mask", torch.triu(torch.ones(H, H), diagonal=1))

    def forward(self, x):
        B, T, _ = x.shape
        W = self.Wh * self.mask
        M = (W - W.t()) - self.gamma * torch.eye(self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = h + self.eps * torch.tanh(h @ M.t() + self.V(x[:, t]) + self.b)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MoERNNet(nn.Module):
    """混合专家 RNN（§4fi，MoE，Shazeer et al. 2017）：K=2 个稠密循环专家，逐 token softmax 门。

    g_t = softmax(W_g x_t)（K=2）；h_t = tanh(lam·h_{t-1} + W_in x_t + Σ_k g_{t,k}·(h_{t-1} W_kᵀ))；
    专家只差循环权重 W_k（K 个 H×H）。参数 ≈ 2 H² + n_in·H（约 dense 的 1.9 倍）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8, K=2):
        super().__init__()
        self.H, self.lam, self.K = H, float(lam), int(K)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(self.K, H, H) * (1.2 / math.sqrt(H)))
        self.Wg = nn.Linear(n_in, self.K)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            g = torch.softmax(self.Wg(xt), dim=-1)  # (B,K)
            mixh = torch.einsum("bk,kij,bj->bi", g, self.W, h)
            h = torch.tanh(self.lam * h + self.W_in(xt) + mixh)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class IRNNNet(nn.Module):
    """IRNN（§4fj，Le, Jaitly & Hinton 2015）：ReLU 循环网络 + 循环权重初始化为单位阵。

    h_t = ReLU(W_rec h_{t-1} + W_in x_t + b)；W_rec 初值 = I（单位阵，可训练）。
    无 lam 衰减、无 tanh 饱和。参数 H² + n_in·H + 2H ≈ 1.15M（同 dense）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.eye(H))
        self.b = nn.Parameter(torch.zeros(H))

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.relu(h @ self.W.t() + self.W_in(x[:, t]) + self.b)
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class GAUNet(nn.Module):
    """门控注意力单元 GAU（§4fk，Hua, Dai, Liu & Le 2022）：GLU 与单头 relu² 注意力合一。

    U = SiLU(W_u x)，V = SiLU(W_v x)（e=H 维）；Z = W_z x（s=128 维）；
    q = gq⊙Z + bq，k = gk⊙Z + bk（逐维可学习 scale/offset）；
    A_ij = relu(q_i·k_j)²（j ≤ i 因果 mask，无 softmax）；V̂ = A V；
    h = (U ⊙ V̂) W_o（H 维）。无相对位置偏置。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, s_dim=128):
        super().__init__()
        self.H, self.sd = H, int(s_dim)
        self.Wu = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wz = nn.Linear(n_in, self.sd)
        self.Wo = nn.Linear(H, H)
        self.gq = nn.Parameter(torch.ones(self.sd))
        self.bq = nn.Parameter(torch.zeros(self.sd))
        self.gk = nn.Parameter(torch.ones(self.sd))
        self.bk = nn.Parameter(torch.zeros(self.sd))

    def forward(self, x):
        B, T, _ = x.shape
        U = torch.nn.functional.silu(self.Wu(x))
        V = torch.nn.functional.silu(self.Wv(x))
        Z = self.Wz(x)
        q = self.gq * Z + self.bq
        k = self.gk * Z + self.bk
        logits = torch.einsum("bid,bjd->bij", q, k)
        A = torch.relu(logits) ** 2
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        A = A.masked_fill(~mask[None, :, :], 0.0)
        Vh = torch.einsum("bij,bje->bie", A, V)
        y = self.Wo(U * Vh)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ALiBiAttention(nn.Module):
    """ALiBi 注意力（§4fl，Press, Smith & Lewis 2021）：qk 点积后加非学习的线性距离偏置。

    8 头、每头 d=128；斜率 m_h = 2^{−8(h+1)/n}（n=8 → 1/2, 1/4, …, 1/256），不学习；
    logits_ij = q_i·k_j/√d + m_h·(j−i)（j ≤ i，即加 m·[0,−1,−2,…]），softmax → V → 拼接各头 → W_o。
    无位置嵌入、无 RoPE。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        hs = torch.arange(1, self.heads + 1, dtype=torch.float32)
        self.register_buffer("slopes", torch.pow(2.0, -8.0 * hs / self.heads))

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        idx = torch.arange(T, dtype=torch.float32, device=x.device)
        dist = idx[:, None] - idx[None, :]  # i - j
        bias = -self.slopes[:, None, None] * dist[None, :, :]  # (hh,T,T): -m*(i-j)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd) + bias[None, :, :, :]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SynthRNN(nn.Module):
    """因果因子化随机合成器（§4fm，Factorized Random Synthesizer，Tay et al. 2021）。

    去掉 Q、K 点积：注意力矩阵由每头可学习的 R1, R2 ∈ R^{maxT×k}（k=8）合成：
    logits_ij = (R1 R2ᵀ)_ij，j ≤ i 因果 mask，softmax → 乘 V（V = W_v x，8 头 d=128）→ 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, k=8, maxT=64):
        super().__init__()
        self.H, self.heads, self.k, self.maxT = H, int(heads), int(k), int(maxT)
        self.d = H // self.heads
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.R1 = nn.Parameter(torch.randn(self.heads, self.maxT, self.k) * 0.5)
        self.R2 = nn.Parameter(torch.randn(self.heads, self.maxT, self.k) * 0.5)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        v = self.Wv(x).view(B, T, hh, dd)
        r1 = self.R1[:, :T, :]
        r2 = self.R2[:, :T, :]
        logits = torch.einsum("hik,hjk->hij", r1, r2)  # (hh,T,T)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class InputDropRNN(nn.Module):
    """输入 dropout RNN（§4fn，Srivastava et al. 2014；Zaremba et al. 2014 输入 dropout）：训练时对输入特征做 dropout。

    训练时每个 forward 对输入 x（B,T,n_in）逐元素采样 mask ~ Bernoulli(keep=0.9)，x_drop = x ⊙ mask / keep；
    eval 时关闭。动力学同 DenseRNN：h_t = tanh(lam·h_{t-1} + W_in x_drop,t + h_{t-1} Wᵀ)。
    参数同 dense（1148928）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8, p=0.1):
        super().__init__()
        self.H, self.lam, self.p = H, float(lam), float(p)
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))

    def forward(self, x):
        B, T, _ = x.shape
        if self.training and self.p > 0:
            keep = 1.0 - self.p
            xin = x * (torch.rand_like(x) < keep).float() / keep
        else:
            xin = x
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + self.W_in(xin[:, t]) + h @ self.W.t())
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class RelPosAttention(nn.Module):
    """带相对位置表示的因果注意力（§4fp，Shaw, Uszkoreit & Vaswani 2018）。

    8 头、每头 d=128；相对位置嵌入 wK, wV ∈ R^{2k+1 × d}（k=32， clips j−i 到 [−k,k]），跨头共享：
    e_ij = (q_i·k_j + q_i·wK_{clip(j−i)}) / √d（j ≤ i 因果 mask）→ softmax → α；
    o_i = Σ_j α_ij (v_j + wV_{clip(j−i)}) → 拼接各头 → W_o。无绝对位置嵌入。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, kclip=32):
        super().__init__()
        self.H, self.heads, self.kclip = H, int(heads), int(kclip)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.rel_k = nn.Parameter(torch.randn(2 * self.kclip + 1, self.d) * 0.02)
        self.rel_v = nn.Parameter(torch.randn(2 * self.kclip + 1, self.d) * 0.02)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        idx_i = torch.arange(T, device=x.device)[:, None]  # query i
        idx_j = torch.arange(T, device=x.device)[None, :]  # key j
        rel = (idx_j - idx_i).clamp(-self.kclip, self.kclip) + self.kclip  # (T,T)
        aK = self.rel_k[rel]  # (T,T,dd)
        aV = self.rel_v[rel]
        logits = (torch.einsum("bihd,bjhd->bhij", q, k)
                  + torch.einsum("bihd,ijd->bhij", q, aK)) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v) + torch.einsum("bhij,ijd->bihd", att, aV)
        y = self.Wo(o.reshape(B, T, self.H))
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ConformerNet(nn.Module):
    """Conformer-lite（§4fq，Gulati et al. 2020）：因果 MHSA 块 + 卷积模块（GLU + 深度可分离因果卷积）残差串接。

    u = W_in x；z = LayerNorm(u)；8 头因果注意力（无位置偏置）→ W_o → y = u + attn；
    c = LayerNorm(y)；pointwise 扩 2H 后 GLU（a⊙σ(b)）；因果 depthwise Conv1d(k=4) → Swish → pointwise 回 H；
    y = y + conv_out。简化：单块、无 Macaron FFN、无相对正余弦编码、无 BN。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, k=4):
        super().__init__()
        self.H, self.heads, self.k = H, int(heads), int(k)
        self.d = H // self.heads
        self.Ein = nn.Linear(n_in, H)
        self.ln1 = nn.LayerNorm(H)
        self.Wq = nn.Linear(H, H)
        self.Wk = nn.Linear(H, H)
        self.Wv = nn.Linear(H, H)
        self.Wo = nn.Linear(H, H)
        self.ln2 = nn.LayerNorm(H)
        self.up = nn.Linear(H, 2 * H)
        self.dw = nn.Conv1d(H, H, self.k, groups=H)
        self.Pw = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        u = self.Ein(x)
        z = self.ln1(u)
        q = self.Wq(z).view(B, T, hh, dd)
        k_ = self.Wk(z).view(B, T, hh, dd)
        v = self.Wv(z).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k_) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = u + self.Wo(o)
        c = self.ln2(y)
        g = self.up(c)
        a, b = g.chunk(2, dim=-1)
        g = a * torch.sigmoid(b)
        gt = g.transpose(1, 2)
        gp = torch.nn.functional.pad(gt, (self.k - 1, 0))
        cv = self.dw(gp)[:, :, :T].transpose(1, 2)
        cv = torch.nn.functional.silu(cv)
        y = y + self.Pw(cv)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SinusoidAttn(nn.Module):
    """正弦绝对位置编码 + 因果注意力（§4fr，Vaswani et al. 2017）：原始 Transformer 的 PE。

    PE[pos, 2i] = sin(pos / 10000^{2i/d})，PE[pos, 2i+1] = cos(pos / 10000^{2i/d})（d=n_in，固定、不学习）；
    x̃_t = x_t + PE[t]；8 头因果注意力：q,k,v = Wq/Wk/Wv x̃，softmax(q kᵀ/√d)（因果 mask）→ V → 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        pe = torch.zeros(64, n_in)
        pos = torch.arange(64, dtype=torch.float32)[:, None]
        i2 = torch.arange(0, n_in, 2, dtype=torch.float32)
        ang = pos / torch.pow(10000.0, i2 / float(n_in))
        pe[:, 0::2] = torch.sin(ang)
        pe[:, 1::2] = torch.cos(ang[:, : n_in // 2])
        self.register_buffer("pe", pe)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        xs = x + self.pe[:T][None, :, :]
        q = self.Wq(xs).view(B, T, hh, dd)
        k = self.Wk(xs).view(B, T, hh, dd)
        v = self.Wv(xs).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class HGRN2Net(nn.Module):
    """HGRN2（§4fs，Qin et al. 2024）：门控线性 RNN 的状态扩张（外积）+ 下界遗忘门。

    8 头、每头 d_h=128：i_t = SiLU(W_i x_t)，g_t = σ(W_g x_t)，o_t = σ(W_o x_t)；
    f_t = β + (1−β)⊙g_t（β = σ(beta_p) 逐维可学习下界，单层）；
    S_t = S_{t-1}·Diag(f_t) + i_t ⊗ (1−f_t)（d_h×d_h 每头）；y_t = S_t · o_t；拼接各头输出 H 维。
    递推式与 GLA 同构（o↔q、(1−f)↔k、i↔v），参数只有 3 个 n_in→H 投影 + β。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.dh = H // self.heads
        self.Wi = nn.Linear(n_in, H)
        self.Wg = nn.Linear(n_in, H)
        self.Wo = nn.Linear(n_in, H)
        self.beta_p = nn.Parameter(torch.zeros(H))

    def forward(self, x):
        B, T, _ = x.shape
        hh, dh = self.heads, self.dh
        beta = torch.sigmoid(self.beta_p).view(hh, dh)
        S = torch.zeros(B, hh, dh, dh, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            i = torch.nn.functional.silu(self.Wi(xt)).view(B, hh, dh)
            g = torch.sigmoid(self.Wg(xt)).view(B, hh, dh)
            o = torch.sigmoid(self.Wo(xt)).view(B, hh, dh)
            f = beta + (1.0 - beta) * g
            S = S * f[..., None, :] + i[..., :, None] * (1.0 - f)[..., None, :]
            y = torch.einsum("bhij,bhj->bhi", S, o).reshape(B, self.H)
            out.append(y)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class BasedNet(nn.Module):
    """Based-lite（§4ft，Arora et al. 2024）：二阶 Taylor 线性注意力（全局）+ 精确因果注意力（局部滑窗，w=64>T 即全因果）。

    全局分支：q',k' = Wq x, Wk x ∈ R^{d'}（d'=8），v = Wv x ∈ R^H；
    φ(x) = [1, x, x_i x_j（i≤j，i=j 权重 1/√2，i<j 权重 1）] 满足 φ(q)·φ(k) = 1 + q·k + (q·k)²/2（K=45）；
    S_t = S_{t-1} + φ(k_t)⊗v_t（K×H），z_t = z_{t-1} + φ(k_t)，y_lin = φ(q_t)ᵀ S_t / (φ(q_t)ᵀ z_t)。
    局部分支：8 头 d=128 因果 softmax 注意力（窗口 64 覆盖全部 T≤19 → 全因果）→ W_o。
    输出 y_t = y_lin_t + y_attn_t（都 H 维）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, dp=8):
        super().__init__()
        self.H, self.heads, self.dp = H, int(heads), int(dp)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.Lq = nn.Linear(n_in, self.dp, bias=False)
        self.Lk = nn.Linear(n_in, self.dp, bias=False)
        self.Lv = nn.Linear(n_in, H)
        pairs = [(i, j) for i in range(self.dp) for j in range(i, self.dp)]
        self.K = 1 + self.dp + len(pairs)
        w = torch.tensor([1.0 / math.sqrt(2.0) if i == j else 1.0 for (i, j) in pairs])
        self.register_buffer("w", w)

    def _phi(self, x):
        # x: (B, dp)
        B, dp = x.shape
        outs = [torch.ones(B, 1, device=x.device), x]
        prods = []
        idx = 0
        for i in range(dp):
            for j in range(i, dp):
                prods.append(x[:, i] * x[:, j] * self.w[idx])
                idx += 1
        outs.append(torch.stack(prods, dim=1))
        return torch.cat(outs, dim=1)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        # local/exact attention branch
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        ya = self.Wo(torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H))
        # global Taylor linear attention branch
        lq = self.Lq(x)
        lk = self.Lk(x)
        lv = self.Lv(x)
        S = torch.zeros(B, self.K, self.H, device=x.device)
        z = torch.zeros(B, self.K, device=x.device)
        out = []
        for t in range(T):
            pk = self._phi(lk[:, t])
            pq = self._phi(lq[:, t])
            S = S + pk[:, :, None] * lv[:, t, None, :]
            z = z + pk
            num = torch.einsum("bk,bkh->bh", pq, S)
            den = (pq * z).sum(-1, keepdim=True) + 1e-6
            out.append(ya[:, t] + num / den)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MLAAttention(nn.Module):
    """多头皮潜注意力 MLA-lite（§4fu，DeepSeek-V2，2024）：低秩 KV 联合压缩。

    8 头、每头 d_h=128；KV 潜变量 c_t = W_DKV x_t ∈ R^{d_c}（d_c=64）；
    k_t = W_UK c_t ∈ R^{1024}，v_t = W_UV c_t；q_t = W_Q x_t（不做 query 压缩）；
    因果 softmax 注意力（q_i·k_j/√d_h）→ 拼接各头 → W_O。
    简化：无解耦 RoPE、无 query 低秩压缩。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, dc=64):
        super().__init__()
        self.H, self.heads, self.dc = H, int(heads), int(dc)
        self.d = H // self.heads
        self.Wd = nn.Linear(n_in, self.dc)
        self.Wuk = nn.Linear(self.dc, H)
        self.Wuv = nn.Linear(self.dc, H)
        self.Wq = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        c = self.Wd(x)
        k = self.Wuk(c).view(B, T, hh, dd)
        v = self.Wuv(c).view(B, T, hh, dd)
        q = self.Wq(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MQAAttention(nn.Module):
    """多查询注意力 MQA（§4fv，Shazeer 2019）：所有头共享同一组 K、V（单头），Q 仍分 8 头。

    q = Wq x → (8 头 × d_h=128)；k = Wk x、v = Wv x → 单头 d_h=128（跨 8 头共享）；
    logits_h = q_h·k / √128（j ≤ i 因果 mask）→ softmax → 乘共享 v → 拼接 8 头 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, self.d)
        self.Wv = nn.Linear(n_in, self.d)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x)  # (B,T,dd) shared
        v = self.Wv(x)
        logits = torch.einsum("bihd,bjd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class GQAAttention(nn.Module):
    """分组查询注意力 GQA（§4fw，Ainslie et al. 2023）：8 个查询头、2 个 KV 组（每组 4 个查询头共享一组 K/V）。

    q = Wq x → (B,T,8,128)；k = Wk x → (B,T,2,128)，v = Wv x → (B,T,2,128)；
    repeat_interleave 4 次到 8 头后：logits_h = q_h·k_g(h)/√128（j ≤ i 因果 mask）→ softmax → 乘 v_g(h) → 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, groups=2):
        super().__init__()
        self.H, self.heads, self.groups = H, int(heads), int(groups)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, self.groups * self.d)
        self.Wv = nn.Linear(n_in, self.groups * self.d)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        rep = hh // self.groups
        k = self.Wk(x).view(B, T, self.groups, dd).repeat_interleave(rep, dim=2)
        v = self.Wv(x).view(B, T, self.groups, dd).repeat_interleave(rep, dim=2)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MegaNet(nn.Module):
    """Mega-lite（§4fx，Ma et al. 2022）：阻尼 EMA + 单头门控注意力 + GRU 式更新门。

    X = W_e x（H 维）；阻尼 EMA：y_t = α⊙X_t + (1−α⊙δ)⊙y_{t-1}（α,δ 逐维 sigmoid 可学习）得 X'；
    Z = SiLU(W_z X')（z=128），Q = κ_q⊙Z+μ_q，K = κ_k⊙Z+μ_k，V = SiLU(W_v X)；
    logits = QKᵀ/√z + b_rel(i−j)（每个相对距离一个可学习标量），因果 softmax → O = att·V；
    γ = SiLU(W_γ X')，φ = σ(W_φ X')，Ĥ = SiLU(W_h X' + U_h(γ⊙O))，Y = φ⊙Ĥ + (1−φ)⊙X。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, z=128, maxT=64, mode="full"):
        super().__init__()
        self.H, self.z, self.maxT, self.mode = H, int(z), int(maxT), mode
        self.We = nn.Linear(n_in, H)
        self.Wz = nn.Linear(H, self.z)
        self.kq = nn.Parameter(torch.ones(self.z))
        self.mq = nn.Parameter(torch.zeros(self.z))
        self.kk = nn.Parameter(torch.ones(self.z))
        self.mk = nn.Parameter(torch.zeros(self.z))
        self.Wv = nn.Linear(H, H)
        self.a_p = nn.Parameter(torch.zeros(H))
        self.d_p = nn.Parameter(torch.zeros(H))
        self.rel = nn.Parameter(torch.zeros(2 * self.maxT - 1))
        self.Wg = nn.Linear(H, H)
        self.Wh = nn.Linear(H, H)
        self.Uh = nn.Linear(H, H, bias=False)
        self.Wp = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        X = self.We(x)
        a = torch.sigmoid(self.a_p)
        d = torch.sigmoid(self.d_p)
        dec = 1.0 - a * d
        y = torch.zeros(B, self.H, device=x.device)
        Xp_l = []
        for t in range(T):
            y = a * X[:, t] + dec * y
            Xp_l.append(y)
        Xp = torch.stack(Xp_l, dim=1)
        if self.mode == "noema":
            Xp = X
        Z = torch.nn.functional.silu(self.Wz(Xp))
        Q = self.kq * Z + self.mq
        K = self.kk * Z + self.mk
        V = torch.nn.functional.silu(self.Wv(X))
        logits = torch.einsum("biz,bjz->bij", Q, K) / math.sqrt(self.z)
        if self.mode != "norel":
            idx = torch.arange(T, device=x.device)
            rel_idx = (idx[None, :] - idx[:, None]).clamp(-(self.maxT - 1), self.maxT - 1) + (self.maxT - 1)
            logits = logits + self.rel[rel_idx][None, :, :]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        O = torch.einsum("bij,bjv->biv", att, V)
        gamma = torch.nn.functional.silu(self.Wg(Xp))
        if self.mode == "nogamma":
            gamma = torch.ones_like(gamma)
        phi_g = torch.sigmoid(self.Wp(Xp))
        Hhat = torch.nn.functional.silu(self.Wh(Xp) + self.Uh(gamma * O))
        if self.mode == "noupdate":
            Y = Hhat
        else:
            Y = phi_g * Hhat + (1.0 - phi_g) * X
        return [Y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SWAAttention(nn.Module):
    """因果滑动窗口注意力 SWA（§4ga，Longformer / Mistral 式）：每个 query 只看最近 w 个 key。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q_i·k_j/√128，仅 j ∈ [i−w+1, i] 可见（窗口 w=8，其余 mask −inf）；
    softmax → V → 拼接 → W_o。T>w 时（mqar8 T=19、mqar4 T=11）窗口会真正截断。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, w=8):
        super().__init__()
        self.H, self.heads, self.w = H, int(heads), int(w)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        idx = torch.arange(T, device=x.device)
        dist = idx[None, :] - idx[:, None]  # i - j
        keep = (dist >= 0) & (dist < self.w)
        logits = logits.masked_fill(~keep[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class DiffAttnNet(nn.Module):
    """差分注意力 Differential Attention（§4gb，Ye et al. 2024）：两套 softmax 注意力图相减去噪。

    8 头，每头 d=64：Q,K 投影各出 2×64（Q1,Q2 / K1,K2），V 每头 2d=128；
    A1 = softmax(Q1K1ᵀ/√d)，A2 = softmax(Q2K2ᵀ/√d)（均因果 mask）；
    λ = exp(λq1·λk1) − exp(λq2·λk2) + λ_init（λ_init=0.8，四个 λ 向量长 64、跨头共享）；
    head_h = (A1 − λ A2) V_h → 每头 RMSNorm ×(1−λ_init) → 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, dd=64, lam_init=0.8):
        super().__init__()
        self.H, self.heads, self.dd = H, int(heads), int(dd)
        self.lam_init = float(lam_init)
        self.Wq = nn.Linear(n_in, self.heads * 2 * self.dd)
        self.Wk = nn.Linear(n_in, self.heads * 2 * self.dd)
        self.Wv = nn.Linear(n_in, self.heads * 2 * self.dd)
        self.Wo = nn.Linear(self.heads * 2 * self.dd, H)
        self.lq1 = nn.Parameter(torch.randn(self.dd) * 0.02)
        self.lk1 = nn.Parameter(torch.randn(self.dd) * 0.02)
        self.lq2 = nn.Parameter(torch.randn(self.dd) * 0.02)
        self.lk2 = nn.Parameter(torch.randn(self.dd) * 0.02)
        self.register_buffer("l1", torch.ones(self.heads * 2 * self.dd))

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.dd
        q = self.Wq(x).view(B, T, hh, 2, dd)
        k = self.Wk(x).view(B, T, hh, 2, dd)
        q1, q2 = q[:, :, :, 0], q[:, :, :, 1]
        k1, k2 = k[:, :, :, 0], k[:, :, :, 1]
        v = self.Wv(x).view(B, T, hh, 2 * dd)
        s = 1.0 / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        lg1 = torch.einsum("bihd,bjhd->bhij", q1, k1) * s
        lg2 = torch.einsum("bihd,bjhd->bhij", q2, k2) * s
        lg1 = lg1.masked_fill(mask[None, None, :, :], float("-inf"))
        lg2 = lg2.masked_fill(mask[None, None, :, :], float("-inf"))
        A1 = torch.softmax(lg1, dim=-1)
        A2 = torch.softmax(lg2, dim=-1)
        lam = torch.exp(self.lq1 @ self.lk1) - torch.exp(self.lq2 @ self.lk2) + self.lam_init
        o = torch.einsum("bhij,bjhe->bihe", A1 - lam * A2, v)  # (B,T,hh,2dd)
        o = o / torch.sqrt((o * o).mean(-1, keepdim=True) + 1e-5)
        o = o * (1.0 - self.lam_init)
        y = self.Wo(o.reshape(B, T, self.H))
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MinGRUNet(nn.Module):
    """minGRU（§4gc，Feng et al. 2024，2410.01201）：去隐藏状态依赖的最小 GRU。

    z_t = σ(W_z x_t)，h̃_t = W_h x_t，h_t = (1−z_t)⊙h_{t−1} + z_t⊙h̃_t；
    门与候选只依赖输入（原论文用并行扫描，本文 T 小直接顺序算）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.Wz = nn.Linear(n_in, H)
        self.Wh = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        z = torch.sigmoid(self.Wz(x))
        hh = self.Wh(x)
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = (1.0 - z[:, t]) * h + z[:, t] * hh[:, t]
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class TTTLinearNet(nn.Module):
    """TTT-Linear-lite（§4gd，Sun et al. 2024，2407.04620）：隐状态是线性模型 W∈R^{d×d}，按自监督重建梯度更新。

    k_t = W_K x_t，v_t = W_V x_t，q_t = W_Q x_t（d=128）；W_0 = 0，内层 η=0.1 固定。
    损失 ℓ(W; x_t) = ||W k_t − v_t||²。
    mode="online"：每步 W_t = W_{t−1} − η (W_{t−1}k_t − v_t) k_tᵀ，z_t = W_t q_t。
    mode="minibatch"：每 mb=8 个 token 为一块，批内先算块梯度 W ← W − η Σ_m (W k_m − v_m) k_mᵀ，块内所有 token 用更新后的 W 输出。
    y_t = W_O z_t。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, d=128, eta=0.1, mb=8, mode="online"):
        super().__init__()
        self.H, self.d, self.eta, self.mb, self.mode = H, int(d), float(eta), int(mb), mode
        self.WK = nn.Linear(n_in, self.d)
        self.WV = nn.Linear(n_in, self.d)
        self.WQ = nn.Linear(n_in, self.d)
        self.WO = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        k = self.WK(x)
        v = self.WV(x)
        q = self.WQ(x)
        W = torch.zeros(B, self.d, self.d, device=x.device)
        out = []
        if self.mode == "online":
            for t in range(T):
                kt, vt, qt = k[:, t], v[:, t], q[:, t]
                err = torch.einsum("bij,bj->bi", W, kt) - vt
                W = W - self.eta * torch.einsum("bi,bj->bij", err, kt)
                z = torch.einsum("bij,bi->bj", W, qt)
                out.append(self.WO(z))
        else:
            for start in range(0, T, self.mb):
                end = min(start + self.mb, T)
                kk = k[:, start:end]
                vv = v[:, start:end]
                err = torch.einsum("bij,bmj->bmi", W, kk) - vv
                W = W - self.eta * torch.einsum("bmi,bmj->bij", err, kk)
                for j in range(end - start):
                    z = torch.einsum("bij,bi->bj", W, q[:, start + j])
                    out.append(self.WO(z))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class TitansNet(nn.Module):
    """Titans-lite 测试时记忆（§4ge，Behrouz, Zhong & Mirrokni 2024/2025，2501.00663）。

    线性长期记忆 M∈R^{d×d}（d=128），动量 S∈R^{d×d}，每样本一个，初值 0。
    k_t = W_K x_t，v_t = W_V x_t，q_t = W_Q x_t；
    损失 ℓ(M; x_t) = ||M k_t − v_t||²，grad_t = (M_{t−1}k_t − v_t) k_tᵀ；
    门（逐维 sigmoid）：η_t = σ(W_η x_t)（动量衰减）、θ_t = σ(W_θ x_t)（学习率）、α_t = σ(W_α x_t)（权重衰减）。
    S_t = η_t ⊙ S_{t−1} − θ_t ⊙ grad_t；M_t = (1 − α_t) ⊙ M_{t−1} + S_t；o_t = M_t q_t；y_t = W_O o_t。
    （论文门为标量/逐维均可，这里取逐维 d，按其 Eq. 13–14。）
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, d=128):
        super().__init__()
        self.H, self.d = H, int(d)
        self.WK = nn.Linear(n_in, self.d)
        self.WV = nn.Linear(n_in, self.d)
        self.WQ = nn.Linear(n_in, self.d)
        self.Weta = nn.Linear(n_in, self.d)
        self.Wth = nn.Linear(n_in, self.d)
        self.Wal = nn.Linear(n_in, self.d)
        self.WO = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        k = self.WK(x)
        v = self.WV(x)
        q = self.WQ(x)
        eta = torch.sigmoid(self.Weta(x))
        th = torch.sigmoid(self.Wth(x))
        al = torch.sigmoid(self.Wal(x))
        M = torch.zeros(B, self.d, self.d, device=x.device)
        S = torch.zeros(B, self.d, self.d, device=x.device)
        out = []
        for t in range(T):
            kt, vt = k[:, t], v[:, t]
            err = torch.einsum("bij,bj->bi", M, kt) - vt
            grad = torch.einsum("bi,bj->bij", err, kt)
            S = eta[:, t, :, None] * S - th[:, t, :, None] * grad
            M = (1.0 - al[:, t, :, None]) * M + S
            z = torch.einsum("bij,bi->bj", M, q[:, t])
            out.append(self.WO(z))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MonarchRNN(nn.Module):
    """Monarch 结构循环 RNN（§4gf，Fu et al. 2023，2310.12109）：循环矩阵是二阶 Monarch 矩阵 M = P L P R P。

    H=1024 分成 nb=32 块 × bs=32；R、L 为块对角（各 32 个 32×32），P 为 (32,32)→转置→展平 的固定置换（P²=I）。
    h_t = tanh(lam·h_{t−1} + W_in x_t + M h_{t−1})，lam=0.8；M 参数 65536（dense 循环矩阵 1048576 的 1/16）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.8, nb=32):
        super().__init__()
        self.H, self.nb, self.lam = H, int(nb), lam
        self.bs = H // self.nb
        self.W_in = nn.Linear(n_in, H)
        sc = 1.2 / math.sqrt(self.bs)
        self.R = nn.Parameter(torch.randn(self.nb, self.bs, self.bs) * sc)
        self.L = nn.Parameter(torch.randn(self.nb, self.bs, self.bs) * sc)
        perm = torch.arange(H).view(self.nb, self.bs).t().reshape(-1)
        self.register_buffer("perm", perm)

    def _mix(self, h):
        B = h.shape[0]
        nb, bs = self.nb, self.bs
        x = h[:, self.perm]
        x = torch.einsum("bnj,njk->bnk", x.view(B, nb, bs), self.R).reshape(B, self.H)
        x = x[:, self.perm]
        x = torch.einsum("bnj,njk->bnk", x.view(B, nb, bs), self.L).reshape(B, self.H)
        x = x[:, self.perm]
        return x

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for t in range(T):
            h = torch.tanh(self.lam * h + self.W_in(x[:, t]) + self._mix(h))
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class StickBreakAttention(nn.Module):
    """Stick-Breaking Attention（§4gg，Tan et al. 2024，2410.17980）：用累积乘积替代 softmax 的因果注意力。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；z_{i,j} = q_j·k_i/√d（i≤j，含自身）；
    A_{i,j} = σ(z_{i,j}) ∏_{i<k≤j}(1−σ(z_{k,j})) = exp(z_{i,j} − Σ_{k=i}^{j} softplus(z_{k,j}))（对数域算，防下溢）；
    o_j = Σ_{i≤j} A_{i,j} v_i → 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        z = torch.einsum("bjhd,bihd->bhji", q, k) / math.sqrt(dd)  # [b,h,j(query),i(key)]
        sp = torch.nn.functional.softplus(z)
        cs = torch.cumsum(sp, dim=-1)  # cs[..., j, i] = sum_{k<=i} sp[j,k]
        diag = torch.stack([cs[:, :, j, j] for j in range(T)], dim=-1)  # [b,h,j]
        prev = torch.cat([torch.zeros_like(cs[..., :1]), cs[..., :-1]], dim=-1)  # cs at i-1
        logA = z - (diag.unsqueeze(-1) - prev)  # [b,h,j,i]: z_{i,j} - sum_{k=i}^{j} sp
        idx = torch.arange(T, device=x.device)
        causal = idx[None, :] <= idx[:, None]  # j >= i
        logA = logA.masked_fill(~causal[None, None, :, :], float("-inf"))
        A = torch.exp(logA)
        o = torch.einsum("bhji,bihd->bjhd", A, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class NativeSparseAttn(nn.Module):
    """Native Sparse Attention-lite（§4gh，Yuan et al. 2025，2502.11089）：压缩 + 选择 + 滑窗三分支，门控相加。

    8 头、每头 d=128；三分支各自独立的 K/V 投影（kc,vc / ks,vs / kw,vw），共享 q = Wq x；
    每块 l=4 个 token：
    - cmp：对 [0, t] 内完整块（⌊(t+1)/4⌋ 个）做均值压缩 k̃_c、ṽ_c（φ 取块内均值，非 MLP），q_t 对这组压缩 key 做 softmax 注意力；
    - slc：用 cmp 分支的 softmax 权重 p_c 作为块重要度，每头取 top-n=2 块，q_t 对选中块内原始 token（slc 分支的 k/v）做 softmax 注意力；
    - win：q_t 对最近 w=4 个 token（含自身，win 分支的 k/v）做 softmax 注意力；
    o_t = g_cmp·o_cmp + g_slc·o_slc + g_win·o_win，g = sigmoid(W_gate x_t) ∈ (0,1)^{3}（每头 3 个标量门）；
    y_t = W_o o_t。没有完整块时 cmp/slc 分支输出 0。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, blk=4, topn=2, win=4):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.blk, self.topn, self.win = int(blk), int(topn), int(win)
        self.Wq = nn.Linear(n_in, H)
        self.Wkc = nn.Linear(n_in, H)
        self.Wvc = nn.Linear(n_in, H)
        self.Wks = nn.Linear(n_in, H)
        self.Wvs = nn.Linear(n_in, H)
        self.Wkw = nn.Linear(n_in, H)
        self.Wvw = nn.Linear(n_in, H)
        self.Wgate = nn.Linear(n_in, self.heads * 3)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd, blk = self.heads, self.d, self.blk
        sc = 1.0 / math.sqrt(dd)
        q = self.Wq(x).view(B, T, hh, dd)
        kc = self.Wkc(x).view(B, T, hh, dd)
        vc = self.Wvc(x).view(B, T, hh, dd)
        ks = self.Wks(x).view(B, T, hh, dd)
        vs = self.Wvs(x).view(B, T, hh, dd)
        kw = self.Wkw(x).view(B, T, hh, dd)
        vw = self.Wvw(x).view(B, T, hh, dd)
        gate = torch.sigmoid(self.Wgate(x)).view(B, T, hh, 3)
        outs = []
        for t in range(T):
            qt = q[:, t]  # (B,hh,dd)
            # window branch
            lo = max(0, t - self.win + 1)
            lg = torch.einsum("bhd,blhd->bhl", qt, kw[:, lo:t + 1]) * sc
            o_win = torch.einsum("bhl,blhd->bhd", torch.softmax(lg, dim=-1), vw[:, lo:t + 1])
            nb = (t + 1) // blk
            if nb > 0:
                kcm = kc[:, :nb * blk].reshape(B, nb, blk, hh, dd).mean(dim=2)
                vcm = vc[:, :nb * blk].reshape(B, nb, blk, hh, dd).mean(dim=2)
                lgc = torch.einsum("bhd,bnhd->bhn", qt, kcm) * sc
                pc = torch.softmax(lgc, dim=-1)
                o_cmp = torch.einsum("bhn,bnhd->bhd", pc, vcm)
                tk = min(self.topn, nb)
                top = torch.topk(pc, tk, dim=-1).indices  # (B,hh,tk)
                bmask = torch.zeros(B, hh, nb, dtype=torch.bool, device=x.device)
                bmask.scatter_(-1, top, True)
                tmask = bmask.repeat_interleave(blk, dim=-1)  # (B,hh,nb*blk)
                lgs = torch.einsum("bhd,blhd->bhl", qt, ks[:, :nb * blk]) * sc
                lgs = lgs.masked_fill(~tmask, float("-inf"))
                o_slc = torch.einsum("bhl,blhd->bhd", torch.softmax(lgs, dim=-1), vs[:, :nb * blk])
            else:
                o_cmp = torch.zeros(B, hh, dd, device=x.device)
                o_slc = torch.zeros(B, hh, dd, device=x.device)
            gt = gate[:, t]  # (B,hh,3)
            ot = gt[:, :, 0:1] * o_cmp + gt[:, :, 1:2] * o_slc + gt[:, :, 2:3] * o_win
            outs.append(ot.reshape(B, self.H))
        y = self.Wo(torch.stack(outs, dim=1))
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MoBAAttention(nn.Module):
    """MoBA-lite（§4gi，Lu et al. 2025，2502.13189）：分块 + top-k 块路由的因果注意力。

    8 头、每头 d=128；B=4，top-k=2；q,k,v = Wq/Wk/Wv x；
    对 query t（当前块 b=⌊t/4⌋）：历史块重要度 s_i = q_t · mean_pool(K[块 i])（i<b），取 top-2 历史块；
    当前块 b 必选（块内因果 mask，只看 ≤ t）；q_t 只对「选中历史块的全部 token + 当前块 ≤t 的 token」做 softmax 注意力；y_t = W_o o_t。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, blk=4, topk=2):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.blk, self.topk = int(blk), int(topk)
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd, blk = self.heads, self.d, self.blk
        sc = 1.0 / math.sqrt(dd)
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        outs = []
        for t in range(T):
            qt = q[:, t]
            bt = t // blk
            if bt > 0:
                kbar = k[:, :bt * blk].reshape(B, bt, blk, hh, dd).mean(dim=2)
                s = torch.einsum("bhd,bnhd->bhn", qt, kbar)
                tk = min(self.topk, bt)
                top = torch.topk(s, tk, dim=-1).indices
                bmask = torch.zeros(B, hh, bt, dtype=torch.bool, device=x.device)
                bmask.scatter_(-1, top, True)
                tmask = bmask.repeat_interleave(blk, dim=-1)
                cur = torch.ones(B, hh, t + 1 - bt * blk, dtype=torch.bool, device=x.device)
                mask = torch.cat([tmask, cur], dim=-1)
            else:
                mask = torch.ones(B, hh, t + 1, dtype=torch.bool, device=x.device)
            lg = torch.einsum("bhd,blhd->bhl", qt, k[:, :t + 1]) * sc
            lg = lg.masked_fill(~mask, float("-inf"))
            att = torch.softmax(lg, dim=-1)
            o = torch.einsum("bhl,blhd->bhd", att, v[:, :t + 1])
            outs.append(o.reshape(B, self.H))
        y = self.Wo(torch.stack(outs, dim=1))
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class GatedAttentionNet(nn.Module):
    """Gated Attention（§4gj，Qiu et al. 2025，2505.06708）：SDPA 输出乘头专属 sigmoid 门。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；因果 softmax 注意力得每头输出 o_t ∈ R^{128}；
    门 g_t = σ(W_gate x_t) ∈ R^{8}（每个头一个标量，per-token、per-head）；
    o'_t = g_t ⊙ o_t（逐头乘），拼接 → W_o。即论文 Eq. 5 的 Y' = Y ⊙ σ(X W_θ)（G1 位置、head-specific、multiplicative、sigmoid）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wgate = nn.Linear(n_in, self.heads)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v)
        g = torch.sigmoid(self.Wgate(x))  # (B,T,hh)
        o = o * g.unsqueeze(-1)
        y = self.Wo(o.reshape(B, T, self.H))
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LogLinearAttn(nn.Module):
    """Log-Linear Attention-lite（§4gk，Guo, Yang et al. 2025，2506.04761）：Fenwick 分桶的 O(log T) 线性注意力状态。

    d=128；q,k,v = Wq/Wk/Wv x；前缀 [0,t] 按 (t+1) 的二进制位分解为大小 2^ℓ 的桶（Fenwick 树），
    每级维护一个 d×d 状态 S^{(ℓ)} = Σ_{s∈桶ℓ} v_s k_sᵀ：新 token 进 level 0，与已有桶逐级 carry 相加（合并成 2^{ℓ+1} 桶）；
    输出权重 λ_t^{(ℓ)} = softplus(W_λ x_t) ≥ 0（数据依赖、每级一个标量），o_t = Σ_ℓ λ_t^{(ℓ)} S^{(ℓ)} q_t；y_t = W_o o_t。
    T≤19 时最高 level 4（桶 16），L=6。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, d=128, L=6):
        super().__init__()
        self.H, self.d, self.L = H, int(d), int(L)
        self.Wq = nn.Linear(n_in, self.d)
        self.Wk = nn.Linear(n_in, self.d)
        self.Wv = nn.Linear(n_in, self.d)
        self.Wlam = nn.Linear(n_in, self.L)
        self.Wo = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)
        lam = torch.nn.functional.softplus(self.Wlam(x))  # (B,T,L)
        S = [None] * self.L
        out = []
        for t in range(T):
            newS = torch.einsum("bi,bj->bij", v[:, t], k[:, t])
            lvl = 0
            while S[lvl] is not None:
                newS = S[lvl] + newS
                S[lvl] = None
                lvl += 1
            S[lvl] = newS
            o = torch.zeros(B, self.d, device=x.device)
            for j in range(self.L):
                if S[j] is not None:
                    o = o + lam[:, t, j:j + 1] * torch.einsum("bij,bj->bi", S[j], q[:, t])
            out.append(self.Wo(o))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class QKNormAttention(nn.Module):
    """QKNorm 注意力（§4gl，Henry et al. 2020，2010.04245；Dehghani et al. 2023 的 QK-Norm）：q,k 先 L2 归一化再点积。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；q,k 各自沿头维做 L2 归一化（‖q‖=‖k‖=1）；
    logits = g_h · (q̂·k̂)，g_h 为每头可学习标量增益（初始 √128，替代 1/√d）；因果 softmax → V → 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.gain = nn.Parameter(torch.full((self.heads,), math.sqrt(self.d)))

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) * self.gain[None, :, None, None]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


def _sparsemax(logits, dim=-1):
    """Sparsemax（Martins & Astudillo 2016）：欧氏投影到概率单纯形，输出精确含零的稀疏权重。"""
    z_sorted, _ = torch.sort(logits, dim=dim, descending=True)
    z_cumsum = torch.cumsum(z_sorted, dim=dim)
    k = torch.arange(1, logits.shape[dim] + 1, device=logits.device, dtype=logits.dtype)
    shape = [1] * logits.dim()
    shape[dim] = -1
    k = k.view(shape)
    support = 1.0 + k * z_sorted > z_cumsum
    k_z = support.sum(dim=dim, keepdim=True).to(logits.dtype)
    tau = (z_cumsum.gather(dim, (k_z - 1).long()) - 1.0) / k_z
    return torch.clamp(logits - tau, min=0.0)


class SparsemaxAttention(nn.Module):
    """Sparsemax 注意力（§4gm，Martins & Astudillo 2016，1602.02068）：把 softmax 换成 sparsemax。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128，因果 mask（未来位置置 -1e9）；
    att = sparsemax(logits)（沿 key 维，精确为零的稀疏概率，行和 = 1）；o = att @ V → 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], -1e9)
        att = _sparsemax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class HymbaLite(nn.Module):
    """Hymba-lite 混合头（§4gn，Dong et al. 2024，2411.13676）：注意力头与 SSM 头并行，归一化后按可学习 β 相加。

    两支各宽 H=1024（与 Hymba Eq. 3 一致：M_attn X 与 M_ssm X 都是 d_model 维，再相加）：
    注意力支：8 个因果 softmax 头，每头 d=128；SSM 支沿用 MambaLite 形式：u_t = W_in x_t → 因果深度 Conv1d(k=4) 得 uc_t；
    a_t = σ(W_a x_t)，h_t = a_t⊙h_{t−1} + (1−a_t)⊙uc_t，S_t = h_t⊙σ(W_z x_t)。
    Hymba Eq. 3：Y_t = W_o( β1⊙RMSNorm(A_t) + β2⊙RMSNorm(S_t) )，β1、β2 为逐通道可学习向量（初值 1）。
    （不含 meta tokens。）
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, h_att=None, k=4):
        super().__init__()
        self.H = H
        self.Ha = H if h_att is None else int(h_att)
        self.Hs = H
        self.heads = self.Ha // 128
        self.d = self.Ha // self.heads
        self.k = int(k)
        self.Wq = nn.Linear(n_in, self.Ha)
        self.Wk = nn.Linear(n_in, self.Ha)
        self.Wv = nn.Linear(n_in, self.Ha)
        self.W_in = nn.Linear(n_in, self.Hs)
        self.conv = nn.Conv1d(self.Hs, self.Hs, self.k, groups=self.Hs)
        self.Wa = nn.Linear(n_in, self.Hs)
        self.Wz = nn.Linear(n_in, self.Hs)
        self.beta1 = nn.Parameter(torch.ones(self.Ha))
        self.beta2 = nn.Parameter(torch.ones(self.Hs))
        self.Wo = nn.Linear(H, H)

    def _rms(self, z):
        return z * torch.rsqrt((z * z).mean(-1, keepdim=True) + 1e-6)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        A = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.Ha)

        u = self.W_in(x).transpose(1, 2)
        up = torch.nn.functional.pad(u, (self.k - 1, 0))
        uc = self.conv(up)[:, :, :T].transpose(1, 2)
        a = torch.sigmoid(self.Wa(x))
        zg = torch.sigmoid(self.Wz(x))
        h = torch.zeros(B, self.Hs, device=x.device)
        outs = []
        for t in range(T):
            h = a[:, t] * h + (1.0 - a[:, t]) * uc[:, t]
            outs.append(h * zg[:, t])
        S = torch.stack(outs, dim=1)

        Y = self.Wo(self.beta1 * self._rms(A) + self.beta2 * self._rms(S))
        return [Y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SambaHybrid(nn.Module):
    """Samba-lite（§4go，Ren et al. 2024，2406.07522）：Mamba 层后接 SWA 层的逐层混合（残差）。

    第一层 Mamba（沿用 MambaLite：W_in → 因果深度 Conv1d(k=4) → 选择性衰减 a_t=σ(W_a x_t)，h_t=a_t⊙h_{t−1}+(1−a_t)⊙uc_t，门 z_t=σ(W_z x_t)），
    得 X1 ∈ R^{T×H}；第二层滑窗注意力 SWA：4 头 d=128（总宽 512），窗口 w=8（含自身，因果），
    X2 = X1 + W_o(SWA(X1))；输出 X2（省略 Pre-Norm、RoPE、SwiGLU MLP）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=4, w=8, k=4):
        super().__init__()
        self.H, self.heads, self.w, self.k = H, int(heads), int(w), int(k)
        self.d = 128
        self.hw = self.heads * self.d
        # layer 1: Mamba-lite
        self.W_in = nn.Linear(n_in, H)
        self.conv = nn.Conv1d(H, H, self.k, groups=H)
        self.Wa = nn.Linear(n_in, H)
        self.Wz = nn.Linear(n_in, H)
        # layer 2: SWA on X1 (H-dim)
        self.Wq = nn.Linear(H, self.hw)
        self.Wk = nn.Linear(H, self.hw)
        self.Wv = nn.Linear(H, self.hw)
        self.Wo = nn.Linear(self.hw, H)

    def forward(self, x):
        B, T, _ = x.shape
        # ---- Mamba layer ----
        u = self.W_in(x).transpose(1, 2)
        up = torch.nn.functional.pad(u, (self.k - 1, 0))
        uc = self.conv(up)[:, :, :T].transpose(1, 2)
        a = torch.sigmoid(self.Wa(x))
        zg = torch.sigmoid(self.Wz(x))
        h = torch.zeros(B, self.H, device=x.device)
        x1 = []
        for t in range(T):
            h = a[:, t] * h + (1.0 - a[:, t]) * uc[:, t]
            x1.append(h * zg[:, t])
        X1 = torch.stack(x1, dim=1)
        # ---- SWA layer (window w, causal, incl self) ----
        hh, dd = self.heads, self.d
        q = self.Wq(X1).view(B, T, hh, dd)
        k = self.Wk(X1).view(B, T, hh, dd)
        v = self.Wv(X1).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        idx = torch.arange(T, device=x.device)
        dist = idx[None, :] - idx[:, None]
        keep = (dist >= 0) & (dist < self.w)
        logits = logits.masked_fill(~keep[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.hw)
        X2 = X1 + self.Wo(o)
        return [X2[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


def _entmax15(logits, mask=None, iters=24):
    """α-entmax（α=1.5，Peters, Niculae & Martins 2019）：p_i = [max(0, (z_i − λ)/3)]²，λ 由二分法使 Σp=1。

    mask 为 True 的位置不参与（置为 min_finite − 1000 保证其 p=0）。
    """
    if mask is not None:
        zmin = logits.masked_fill(mask, float("inf")).amin(dim=-1, keepdim=True)
        zmax = logits.masked_fill(mask, float("-inf")).amax(dim=-1, keepdim=True)
        z = logits.masked_fill(mask, 0.0)
        z = torch.where(mask, zmin - 1000.0, z)
    else:
        z = logits
        zmin = z.amin(dim=-1, keepdim=True)
        zmax = z.amax(dim=-1, keepdim=True)
    lo = zmin - 10.0
    hi = zmax
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        p = torch.clamp((z - mid) / 3.0, min=0.0) ** 2
        sm = p.sum(dim=-1, keepdim=True)
        lo = torch.where(sm >= 1.0, mid, lo)
        hi = torch.where(sm >= 1.0, hi, mid)
    lam = 0.5 * (lo + hi)
    return torch.clamp((z - lam) / 3.0, min=0.0) ** 2


class EntmaxAttention(nn.Module):
    """α-entmax 注意力（§4gp，α=1.5，Peters, Niculae & Martins 2019，1905.05702）：softmax 的 α-稀疏推广。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128，因果 mask；
    att = α-entmax(logits)（α=1.5：p_i = [max(0, (z_i − λ)/3)]²，λ 由二分法使行和为 1；介于 softmax(α=1) 与 sparsemax(α=2) 之间）；
    o = att @ V → 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        mask = mask[None, None, :, :].expand(B, hh, T, T)
        att = _entmax15(logits, mask=mask)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class RWKV7Lite(nn.Module):
    """RWKV-7 / Goose 极简版（§4gq，Peng et al. 2025，2503.14456）：扩展 delta 规则的多头矩阵状态。

    单头 d=128 的 WKV 状态 W ∈ R^{128×128}（行=value 维、列=key 维，初值 0）：
    r,k,v = W_r/W_k/W_v x；w_t = exp(−softplus(W_w x_t)) ∈ (0,1)^128（向量衰减）；
    a_t = σ(W_a x_t) ∈ (0,1)^128（in-context 学习率）；κ_t = k_t ⊙ ξ，κ̂_t = κ_t/||κ_t||₂（移除 key，单位范数）；
    k̃_t = k_t ⊙ a_t（替换 key）；g_t = σ(W_g x_t)。
    论文 Eq. 17：W_t = W_{t−1}(diag(w_t) − κ̂_tᵀ(a_t⊙κ̂_t)) + v_tᵀ k̃_t（按 diag + rank-1 展开 O(d²) 实现）；
    输出 o_t = W_t r_t（value 维），y_t = W_o(o_t ⊙ g_t)。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, d=128):
        super().__init__()
        self.H, self.d = H, int(d)
        self.Wr = nn.Linear(n_in, self.d)
        self.Wk = nn.Linear(n_in, self.d)
        self.Wv = nn.Linear(n_in, self.d)
        self.Ww = nn.Linear(n_in, self.d)
        self.Wa = nn.Linear(n_in, self.d)
        self.Wg = nn.Linear(n_in, self.d)
        self.xi = nn.Parameter(torch.ones(self.d))
        self.Wo = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        d = self.d
        r = self.Wr(x)
        k = self.Wk(x)
        v = self.Wv(x)
        w = torch.exp(-torch.nn.functional.softplus(self.Ww(x)))
        a = torch.sigmoid(self.Wa(x))
        g = torch.sigmoid(self.Wg(x))
        kappa = k * self.xi
        khat = kappa / (kappa.norm(dim=-1, keepdim=True) + 1e-6)
        ktil = k * a
        W = torch.zeros(B, d, d, device=x.device)
        out = []
        for t in range(T):
            kt = khat[:, t]
            at = a[:, t]
            u = torch.einsum("bij,bj->bi", W, kt)
            W = W * w[:, t, None, :] - torch.einsum("bi,bj->bij", u, at * kt)
            W = W + torch.einsum("bi,bj->bij", v[:, t], ktil[:, t])
            o = torch.einsum("bij,bj->bi", W, r[:, t])
            out.append(self.Wo(o * g[:, t]))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class TransformerBlockLite(nn.Module):
    """标准 Transformer 块（§4gr，Vaswani et al. 2017；Shazeer 2020 SwiGLU；Zhang & Sennrich 2019 RMSNorm；LLaMA 2023 预归一化）：

    emb: Linear(n_in, 512)；X = emb(x) ∈ R^{T×512}；
    (1) 注意力子层（Pre-RMSNorm）：Z = RMSNorm(X)（带可学习增益），q,k,v = Wq/Wk/Wv Z，4 头 d=128，因果 softmax，Wo → X1 = X + Wo(attn)；
    (2) 前馈子层（Pre-RMSNorm）：Z2 = RMSNorm(X1)，SwiGLU：W2( SiLU(W1 Z2) ⊙ W3 Z2 )（hidden 512）→ X2 = X1 + FFN；
    输出 y_t = W_out X2_t（512 → H）。参数约 2.41M（约为 dense 的 2.1 倍）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, d=512, heads=4, ffn=512):
        super().__init__()
        self.H, self.d, self.heads, self.ffn = H, int(d), int(heads), int(ffn)
        self.hd = self.d // self.heads
        self.emb = nn.Linear(n_in, self.d)
        self.g1 = nn.Parameter(torch.ones(self.d))
        self.Wq = nn.Linear(self.d, self.d)
        self.Wk = nn.Linear(self.d, self.d)
        self.Wv = nn.Linear(self.d, self.d)
        self.Wo = nn.Linear(self.d, self.d)
        self.g2 = nn.Parameter(torch.ones(self.d))
        self.W1 = nn.Linear(self.d, self.ffn, bias=False)
        self.W3 = nn.Linear(self.d, self.ffn, bias=False)
        self.W2 = nn.Linear(self.ffn, self.d, bias=False)
        self.Wout = nn.Linear(self.d, H)

    def _rms(self, z, g):
        return z * torch.rsqrt((z * z).mean(-1, keepdim=True) + 1e-6) * g

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.hd
        X = self.emb(x)
        Z = self._rms(X, self.g1)
        q = self.Wq(Z).view(B, T, hh, dd)
        k = self.Wk(Z).view(B, T, hh, dd)
        v = self.Wv(Z).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        A = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.d)
        X1 = X + self.Wo(A)
        Z2 = self._rms(X1, self.g2)
        F = self.W2(torch.nn.functional.silu(self.W1(Z2)) * self.W3(Z2))
        X2 = X1 + F
        Y = self.Wout(X2)
        return [Y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class HedgehogNet(nn.Module):
    """Hedgehog 可学习线性注意力（§4gs，Zhang et al. 2024，2402.04347）：可训练 MLP 特征图模仿 softmax 的尖峰注意力。

    16 头、每头 d=64；q,k,v = W_q/W_k/W_v x；每头一个可训练特征图 φ(x) = softmax(W_feat x + b)（向量长 d'=64，按输出维 softmax，论文 Eq. 5 稳定版）；
    S_t = S_{t−1} + φ(k_t) v_tᵀ（d'×d），z_t = z_{t−1} + φ(k_t)；
    o_t = φ(q_t)ᵀ S_t / (φ(q_t)ᵀ z_t)；拼接各头 → W_o。无 decay、无门控。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, heads=16):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.Wfeat = nn.Parameter(torch.randn(self.heads, self.d, self.d) / math.sqrt(self.d))
        self.bfeat = nn.Parameter(torch.zeros(self.heads, self.d))

    def _phi(self, z):
        u = torch.einsum("bhd,hde->bhe", z, self.Wfeat) + self.bfeat[None]
        return torch.softmax(u, dim=-1)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        S = torch.zeros(B, hh, dd, dd, device=x.device)
        zsum = torch.zeros(B, hh, dd, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            q = self.Wq(xt).view(B, hh, dd)
            k = self.Wk(xt).view(B, hh, dd)
            v = self.Wv(xt).view(B, hh, dd)
            pq = self._phi(q)
            pk = self._phi(k)
            S = S + pk[..., :, None] * v[..., None, :]
            zsum = zsum + pk
            num = torch.einsum("bhd,bhde->bhe", pq, S)
            den = (pq * zsum).sum(-1, keepdim=True) + 1e-6
            o = (num / den).reshape(B, self.H)
            out.append(self.Wo(o))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SoftCapAttention(nn.Module):
    """Soft-cap 注意力（§4gt，Gemma 2，Team Gemma 2024，2408.00118）：logits 过 soft_cap·tanh(logits/soft_cap)。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128；软截断 logits ← 50·tanh(logits/50)（Gemma 2 自注意力层 soft_cap=50）；
    因果 mask 后 softmax → V → 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, cap=50.0):
        super().__init__()
        self.H, self.heads, self.cap = H, int(heads), float(cap)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        logits = self.cap * torch.tanh(logits / self.cap)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MirasYaad(nn.Module):
    """Miras-Yaad 测试时记忆（§4gu，Behrouz et al. 2025，2504.13173）：Huber 注意偏置 + 数据依赖 retention 门。

    线性记忆 W ∈ R^{128×128}（行=value 维、列=key 维，初值 0），d=128；
    k_t = W_K x_t，v_t = W_V x_t，q_t = W_Q x_t；
    注意偏置 ℓ(W; k_t, v_t) = Huber(||W k_t − v_t||₂)（论文式 15/24 的向量形式）：
    r_t = W_{t−1} k_t − v_t；若 ||r_t||₂ ≤ δ_t 则 g_t = r_t，否则 g_t = δ_t·r_t/||r_t||₂（δ_t = σ(W_δ x_t)）；
    更新（论文式 26）：W_t = α_t ⊙_{行} W_{t−1} − η_t · g_t k_tᵀ，α_t = σ(W_α x_t) ∈ (0,1)^d（逐 value 行 retention 门）、η_t = σ(W_η x_t)（标量学习率）；
    输出 o_t = W_t q_t，y_t = W_O o_t。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, d=128):
        super().__init__()
        self.H, self.d = H, int(d)
        self.WK = nn.Linear(n_in, self.d)
        self.WV = nn.Linear(n_in, self.d)
        self.WQ = nn.Linear(n_in, self.d)
        self.WA = nn.Linear(n_in, self.d)
        self.Weta = nn.Linear(n_in, 1)
        self.Wdel = nn.Linear(n_in, 1)
        self.WO = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        d = self.d
        k = self.WK(x)
        v = self.WV(x)
        q = self.WQ(x)
        alpha = torch.sigmoid(self.WA(x))          # (B,T,d)
        eta = torch.sigmoid(self.Weta(x))          # (B,T,1)
        delta = torch.sigmoid(self.Wdel(x))        # (B,T,1)
        W = torch.zeros(B, d, d, device=x.device)
        out = []
        for t in range(T):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            r = torch.einsum("bij,bj->bi", W, kt) - vt
            rn = r.norm(dim=-1, keepdim=True) + 1e-6
            scale = torch.clamp(delta[:, t] / rn, max=1.0)
            g = r * scale
            W = alpha[:, t, :, None] * W - eta[:, t, :, None] * torch.einsum("bi,bj->bij", g, kt)
            o = torch.einsum("bij,bj->bi", W, qt)
            out.append(self.WO(o))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class KDANet(nn.Module):
    """Kimi Delta Attention / KDA 极简版（§4gv，Kimi Team 2025，2510.26692）：对角门控的 delta 规则多头矩阵状态。

    8 头、每头 d_k=d_v=128；q,k,v = W_q/W_k/W_v x；
    α_t = σ(W_α x_t) ∈ (0,1)^{8×128}（逐头、逐 key 通道的对角衰减，细粒度门）；
    β_t = σ(W_β x_t) ∈ (0,1)^{8}（逐头、逐 token 的学习率标量）；
    状态 S ∈ R^{128×128}（初值 0），论文 Eq. 1：
    S_t = (I − β_t k_t k_tᵀ) Diag(α_t) S_{t−1} + β_t k_t v_tᵀ，按 O(d²) 展开：u = α⊙_{行} S；S_t = u + β k (v − kᵀu)ᵀ；
    o_t = S_tᵀ q_t（128 维/头），拼接各头 → W_o。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wa = nn.Linear(n_in, H)
        self.Wb = nn.Linear(n_in, self.heads)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        alpha = torch.sigmoid(self.Wa(x)).view(B, T, hh, dd)
        beta = torch.sigmoid(self.Wb(x))  # (B,T,hh)
        S = torch.zeros(B, hh, dd, dd, device=x.device)
        out = []
        for t in range(T):
            kt = k[:, t]
            u = alpha[:, t, :, :, None] * S
            pred = torch.einsum("bhd,bhde->bhe", kt, u)
            delta = v[:, t] - pred
            S = u + beta[:, t, :, None, None] * torch.einsum("bhd,bhe->bhde", kt, delta)
            o = torch.einsum("bhde,bhd->bhe", S, q[:, t]).reshape(B, self.H)
            out.append(self.Wo(o))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class FeedbackTransformerLite(nn.Module):
    """Feedback Transformer-lite（§4gw，Fan et al. 2020，2002.09402）：注意力 key/value 来自过去步的“反馈记忆” m_{<t}。

    内部宽 512，4 头 d=128；e_t = emb(x_t)（Linear n_in→512）；
    m_t = a0·e_t + a1·h_t，(a0, a1) = softmax(w)（2 个可学习标量，Eq. 1 的 L=1 简化）；
    第 t 步：q_t = W_q e_t，K/V = W_k m_s / W_v m_s（s < t，严格过去，不含自身），h_t = e_t + W_o(softmax(q_t Kᵀ/√128) V)；
    t=0 无记忆 → h_0 = e_0；y_t = W_out h_t（512 → H）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, d=512, heads=4):
        super().__init__()
        self.H, self.d, self.heads = H, int(d), int(heads)
        self.hd = self.d // self.heads
        self.emb = nn.Linear(n_in, self.d)
        self.Wq = nn.Linear(self.d, self.d)
        self.Wk = nn.Linear(self.d, self.d)
        self.Wv = nn.Linear(self.d, self.d)
        self.Wo = nn.Linear(self.d, self.d)
        self.Wout = nn.Linear(self.d, H)
        self.wlog = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.hd
        e = self.emb(x)
        a = torch.softmax(self.wlog, dim=0)
        mem = []
        outs = []
        for t in range(T):
            et = e[:, t]
            if t == 0:
                ht = et
            else:
                M = torch.stack(mem, dim=1)                       # (B,t,512)
                q = self.Wq(et).view(B, hh, dd)
                k = self.Wk(M).view(B, t, hh, dd)
                v = self.Wv(M).view(B, t, hh, dd)
                logits = torch.einsum("bhd,bthd->bht", q, k) / math.sqrt(dd)
                att = torch.softmax(logits, dim=-1)
                o = torch.einsum("bht,bthd->bhd", att, v).reshape(B, self.d)
                ht = et + self.Wo(o)
            mem.append(a[0] * et + a[1] * ht)
            outs.append(ht)
        Y = self.Wout(torch.stack(outs, dim=1))
        return [Y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ReBasedNet(nn.Module):
    """ReBased 线性注意力极简版（§4gx，Aksenov et al. 2024，2402.10644）：可学习二次核特征图 φ(x) = (γ⊙LN(x)+β)²。

    16 头、每头 d=64；q,k,v = W_q/W_k/W_v x；每头 LayerNorm（无仿射权重，只有可学习 γ、β 向量）后逐元素平方：
    φ(x) = (γ ⊙ LayerNorm(x) + β)²（γ、β 逐 head 逐维可学习，长 64）；
    S_t = S_{t−1} + φ(k_t) v_tᵀ（64×64），z_t = z_{t−1} + φ(k_t)；
    o_t = φ(q_t)ᵀ S_t / (φ(q_t)ᵀ z_t)；拼接各头 → W_o。无 decay、无门控。
    （简化：未做 ReBased 原版的 cross-term 特征提升，只保留 (γ·norm+β)² 的逐维二次核。）
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, heads=16):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.gamma = nn.Parameter(torch.ones(self.heads, self.d))
        self.beta = nn.Parameter(torch.zeros(self.heads, self.d))

    def _phi(self, z):
        mu = z.mean(dim=-1, keepdim=True)
        var = z.var(dim=-1, keepdim=True, unbiased=False)
        ln = (z - mu) / torch.sqrt(var + 1e-5)
        return (self.gamma[None] * ln + self.beta[None]) ** 2

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        S = torch.zeros(B, hh, dd, dd, device=x.device)
        zsum = torch.zeros(B, hh, dd, device=x.device)
        out = []
        for t in range(T):
            xt = x[:, t]
            q = self.Wq(xt).view(B, hh, dd)
            k = self.Wk(xt).view(B, hh, dd)
            v = self.Wv(xt).view(B, hh, dd)
            pq = self._phi(q)
            pk = self._phi(k)
            S = S + pk[..., :, None] * v[..., None, :]
            zsum = zsum + pk
            num = torch.einsum("bhd,bhde->bhe", pq, S)
            den = (pq * zsum).sum(-1, keepdim=True) + 1e-6
            o = (num / den).reshape(B, self.H)
            out.append(self.Wo(o))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class AFTNet(nn.Module):
    """Attention Free Transformer / AFT-full（§4gy，Zhai et al. 2021，2105.14103）：逐特征维度的无点积注意力。

    8 头、每头 d=128；Q,K,V = W_q/W_k/W_v x；
    对每个 query t 与特征维 i：Y_t^i = σ(Q_t^i) · Σ_{t'≤t} softmax_{t'}(K_{t'}^i + w_{t,t'}) · V_{t'}^i，
    其中 w ∈ R^{maxT×maxT}（截断到 T×T，每对位置一个可学习标量偏置，因果只用 t'≤t）；拼接各头 → W_o。
    （maxT=32，T≤32 时截取 w[:T,:T]。）
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, maxT=32):
        super().__init__()
        self.H, self.heads, self.maxT = H, int(heads), int(maxT)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.w = nn.Parameter(torch.zeros(self.maxT, self.maxT))

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        sq = torch.sigmoid(q)
        w = self.w[:T, :T]
        outs = []
        for t in range(T):
            lg = k[:, :t + 1] + w[t, :t + 1][None, :, None, None]   # (B,t+1,hh,dd)
            att = torch.softmax(lg, dim=1)                          # over t'
            o = (att * v[:, :t + 1]).sum(dim=1)                     # (B,hh,dd)
            y = self.Wo((sq[:, t] * o).reshape(B, self.H))
            outs.append(y)
        return outs

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class TransformerXLLite(nn.Module):
    """Transformer-XL-lite（§4gz，Dai et al. 2019，1901.02860）：段级循环——每段注意力只看「本段因果 + 前一段全部」。

    内部宽 512、4 头 d=128；e_t = emb(x_t)（Linear n_in→512）；段长 L=6；
    q,k,v = W_q/W_k/W_v e；logits = q·k/√128；mask 允许 i ≤ j（本段因果）或 ⌊i/L⌋ = ⌊j/L⌋ − 1（前一段全部，等价于缓存上一段 hidden 的 K/V）；
    因果 softmax → V → W_o → 残差 e + o → y_t = W_out(h_t)（512 → H）。
    （无相对位置编码；1 层。）
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, d=512, heads=4, seg=6):
        super().__init__()
        self.H, self.d, self.heads, self.seg = H, int(d), int(heads), int(seg)
        self.hd = self.d // self.heads
        self.emb = nn.Linear(n_in, self.d)
        self.Wq = nn.Linear(self.d, self.d)
        self.Wk = nn.Linear(self.d, self.d)
        self.Wv = nn.Linear(self.d, self.d)
        self.Wo = nn.Linear(self.d, self.d)
        self.Wout = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.hd
        e = self.emb(x)
        q = self.Wq(e).view(B, T, hh, dd)
        k = self.Wk(e).view(B, T, hh, dd)
        v = self.Wv(e).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        idx = torch.arange(T, device=x.device)
        seg_id = idx // self.seg
        allow = (idx[None, :] <= idx[:, None]) & (seg_id[None, :] >= seg_id[:, None] - 1)
        logits = logits.masked_fill(~allow[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.d)
        h = e + self.Wo(o)
        Y = self.Wout(h)
        return [Y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class S5Lite(nn.Module):
    """S5-lite（§4ha，Smith, Warrington & Linderman 2022，2208.04933）：对角 SSM + MIMO（满秩 B、C）+ 跳连 D。

    u_t = W_in x_t ∈ R^H；状态 h_t ∈ R^P（P=256），对角衰减 a = exp(logA)（初始化 linspace(0.5, 0.99)）；
    B ∈ R^{P×H}、C ∈ R^{H×P} 均为满矩阵（MIMO，区别于 S4/ssm@1 的逐状态标量输入输出）；
    h_t = a⊙h_{t−1} + B u_t；y_t = C h_t + D⊙u_t（D 逐维可学习、初值 1）。参数约 0.63M（dense 的约 0.55 倍）。
    """

    fam = "ssm"

    def __init__(self, n_in, H, lam=None, P=256):
        super().__init__()
        self.H, self.P = H, int(P)
        self.Win = nn.Linear(n_in, H)
        self.B = nn.Parameter(torch.randn(self.P, H) / math.sqrt(H))
        self.C = nn.Parameter(torch.randn(H, self.P) / math.sqrt(self.P))
        a = torch.linspace(0.5, 0.99, self.P)
        self.logA = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(H))

    def forward(self, x):
        Bn, T, _ = x.shape
        u = self.Win(x)
        a = torch.exp(self.logA)
        h = torch.zeros(Bn, self.P, device=x.device)
        out = []
        for t in range(T):
            ut = u[:, t]
            h = a * h + ut @ self.B.t()
            y = h @ self.C.t() + self.D * ut
            out.append(y)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class CfCNet(nn.Module):
    """Closed-form Continuous-time 网络（§4hb，Hasani et al. 2021，2106.13898）：闭式时间连续门控循环。

    三个网络（各自为输入 + 隐状态线性组合）：
    f = W_f x_t + U_f h_{t−1}（时间常数网络）；g = tanh(W_g x_t + U_g h_{t−1})；h̃ = tanh(W_h x_t + U_h h_{t−1})；
    x_t = σ(−f·t) ⊙ g + (1 − σ(−f·t)) ⊙ h̃，t=1.0（等间隔固定，论文式 10）。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, t=1.0):
        super().__init__()
        self.H = H
        self.t = float(t)
        self.Wf = nn.Linear(n_in, H)
        self.Uf = nn.Linear(H, H)
        self.Wg = nn.Linear(n_in, H)
        self.Ug = nn.Linear(H, H)
        self.Wh = nn.Linear(n_in, H)
        self.Uh = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device)
        out = []
        for step in range(T):
            xt = x[:, step]
            f = self.Wf(xt) + self.Uf(h)
            g = torch.tanh(self.Wg(xt) + self.Ug(h))
            hh = torch.tanh(self.Wh(xt) + self.Uh(h))
            gate = torch.sigmoid(-f * self.t)
            h = gate * g + (1.0 - gate) * hh
            out.append(h)
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SinkAttention(nn.Module):
    """注意力 sink logit 注意力（§4hc，Miller 2023 "Attention Is Off By One"；Xiao et al. 2023 attention sinks；gpt-oss 2025）：每头一个可学习零选项 logit。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128（因果 mask，未来位置 -inf）；
    每头加一个可学习标量 b_h（初值 0）：在 key 维末尾拼一列 b_h 后做 softmax（等价分母加 exp(b_h)），该列对应 value=0；
    o_t = Σ_{s≤t} p_{t,s} v_s（sink 列的权重不进输出）；拼接各头 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.sink = nn.Parameter(torch.zeros(self.heads))

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        sink_col = self.sink[None, :, None, None].expand(B, hh, T, 1)
        ext = torch.cat([logits, sink_col], dim=-1)             # (B,hh,T,T+1)
        att = torch.softmax(ext, dim=-1)[..., :T]               # drop sink column
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class CompressiveLite(nn.Module):
    """Compressive Transformer-lite（§4hd，Rae et al. 2019，1911.05507）：段级记忆 + 旧段压缩记忆。

    内部宽 512、4 头 d=128；e_t = emb(x_t)（Linear n_in→512）；段长 L=6；
    q,k,v = W_q/W_k/W_v e；对 query t（段 s=⌊t/L⌋）：allowed = 本段 ≤t 的 token + 前一段全部 token + 更早各段各 1 个压缩 token
    （k̄_j = 段 j 的 key 均值，v̄_j = 段 j 的 value 均值，j ≤ s−2；简化：均值压缩而非 strided conv+pool）；
    因果 softmax → V → W_o → 残差 e+o → y_t = W_out(h_t)（512 → H）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, d=512, heads=4, seg=6):
        super().__init__()
        self.H, self.d, self.heads, self.seg = H, int(d), int(heads), int(seg)
        self.hd = self.d // self.heads
        self.emb = nn.Linear(n_in, self.d)
        self.Wq = nn.Linear(self.d, self.d)
        self.Wk = nn.Linear(self.d, self.d)
        self.Wv = nn.Linear(self.d, self.d)
        self.Wo = nn.Linear(self.d, self.d)
        self.Wout = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd, L = self.heads, self.hd, self.seg
        e = self.emb(x)
        q = self.Wq(e).view(B, T, hh, dd)
        k = self.Wk(e).view(B, T, hh, dd)
        v = self.Wv(e).view(B, T, hh, dd)
        nfull = T // L
        if nfull >= 1:
            kbar = k[:, :nfull * L].reshape(B, nfull, L, hh, dd).mean(dim=2)
            vbar = v[:, :nfull * L].reshape(B, nfull, L, hh, dd).mean(dim=2)
        else:
            kbar = vbar = None
        hs = []
        for t in range(T):
            s = t // L
            idx = list(range(s * L, t + 1))
            if s >= 1:
                idx = list(range((s - 1) * L, s * L)) + idx
            keys = k[:, idx]
            vals = v[:, idx]
            if s >= 2 and kbar is not None:
                keys = torch.cat([keys, kbar[:, :s - 1]], dim=1)
                vals = torch.cat([vals, vbar[:, :s - 1]], dim=1)
            qt = q[:, t]
            lg = torch.einsum("bhd,blhd->bhl", qt, keys) / math.sqrt(dd)
            att = torch.softmax(lg, dim=-1)
            o = torch.einsum("bhl,blhd->bhd", att, vals).reshape(B, self.d)
            hs.append(e[:, t] + self.Wo(o))
        Y = self.Wout(torch.stack(hs, dim=1))
        return [Y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class PerceiverLite(nn.Module):
    """Perceiver-lite（§4he，Jaegle et al. 2021，2103.03206）：因果潜变量瓶颈（learned latent array 逐步交叉注意力）。

    内部宽 512、4 头 d_k=128；e_t = emb(x_t)（Linear n_in→512）；潜变量 Z ∈ R^{8×512}（8 个可学习初始向量）；
    每步 t：
      (1) 潜变量更新：Z ← Z + W_o1(CrossAttn(Q=W_q1 Z, K/V=W_k1/W_v1 [Z; e_t]))（潜变量看自身 + 当前输入，严格因果）；
      (2) 读出：y_t = W_out( W_o2(CrossAttn(Q=W_q2 e_t, K/V=W_k2/W_v2 Z)) )（当前输入只看潜变量，512 → 1024）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, d=512, m=8, heads=4):
        super().__init__()
        self.H, self.d, self.m, self.heads = H, int(d), int(m), int(heads)
        self.hd = self.d // self.heads
        self.emb = nn.Linear(n_in, self.d)
        self.Z0 = nn.Parameter(torch.randn(self.m, self.d) * 0.02)
        self.Wq1 = nn.Linear(self.d, self.d)
        self.Wk1 = nn.Linear(self.d, self.d)
        self.Wv1 = nn.Linear(self.d, self.d)
        self.Wo1 = nn.Linear(self.d, self.d)
        self.Wq2 = nn.Linear(self.d, self.d)
        self.Wk2 = nn.Linear(self.d, self.d)
        self.Wv2 = nn.Linear(self.d, self.d)
        self.Wo2 = nn.Linear(self.d, self.d)
        self.Wout = nn.Linear(self.d, H)

    def _attn(self, q, k, v, B, nq, nk):
        hh, dd = self.heads, self.hd
        q = q.view(B, nq, hh, dd)
        k = k.view(B, nk, hh, dd)
        v = v.view(B, nk, hh, dd)
        lg = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        at = torch.softmax(lg, dim=-1)
        return torch.einsum("bhij,bjhd->bihd", at, v).reshape(B, nq, self.d)

    def forward(self, x):
        B, T, _ = x.shape
        e = self.emb(x)
        Z = self.Z0[None].expand(B, self.m, self.d)
        outs = []
        for t in range(T):
            et = e[:, t]
            kv_src = torch.cat([Z, et[:, None]], dim=1)
            o1 = self._attn(self.Wq1(Z), self.Wk1(kv_src), self.Wv1(kv_src), B, self.m, self.m + 1)
            Z = Z + self.Wo1(o1)
            o2 = self._attn(self.Wq2(et)[:, None], self.Wk2(Z), self.Wv2(Z), B, 1, self.m)[:, 0]
            outs.append(self.Wo2(o2))
        Y = self.Wout(torch.stack(outs, dim=1))
        return [Y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class DynamicConvLite(nn.Module):
    """DynamicConv-lite（§4hf，Wu et al. 2019，1901.10430）：输入依赖的逐头动态因果卷积。

    8 头、每头 d=128，核宽 K=20（覆盖 T≤19 的全部历史位置）；
    v_t = W_v x_t；每头每步动态权重 w_{t,k} = softmax_k(W_dyn x_t) ∈ Δ^{K}（长度 K 的位置权重，输入依赖、跨通道共享）；
    o_t = Σ_{k=0}^{K−1} w_{t,k} ⊙ v_{t−k}（t−k<0 补零）；y_t = W_o(o_t)。参数约 1.17M（≈ dense 的 1.02 倍）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, K=20):
        super().__init__()
        self.H, self.heads, self.K = H, int(heads), int(K)
        self.d = H // self.heads
        self.Wv = nn.Linear(n_in, H)
        self.Wdyn = nn.Linear(n_in, self.heads * self.K)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd, K = self.heads, self.d, self.K
        v = self.Wv(x).view(B, T, hh, dd)
        w = torch.softmax(self.Wdyn(x).view(B, T, hh, K), dim=-1)
        vp = torch.cat([torch.zeros(B, K - 1, hh, dd, device=x.device), v], dim=1)
        outs = []
        for t in range(T):
            idx = torch.arange(t + K - 1, t - 1, -1, device=x.device)
            vv = vp[:, idx]                                            # (B,K,hh,dd)
            wt = w[:, t].permute(0, 2, 1).unsqueeze(-1)               # (B,K,hh,1)
            outs.append((vv * wt).sum(dim=1))
        O = torch.stack(outs, dim=1).reshape(B, T, self.H)
        Y = self.Wo(O)
        return [Y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ExpireSpanAttention(nn.Module):
    """Expire-Span 注意力（§4hh，Sukhbaatar et al. 2021，2105.06548）：每个记忆 token 学一个过期跨度，过期后的 key 掩掉。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128（因果 mask）；
    每 token 一个跨头共享的过期跨度 e_i = L·σ(w^T x_i + b) ∈ [0, L]（L=32；w∈R^{n_in}、b 标量）；
    查询 t 对 key i 的剩余跨度 r_{t,i} = e_i − (t − i)；软掩码 m_{t,i} = clamp(1 + r_{t,i}/R, 0, 1)（R=2，论文式 5）；
    a'_{t,i} ∝ m_{t,i}·exp(logits_{t,i})（m=0 置 -inf）；o_t = Σ_i a' v_i → 拼接 → W_o。
    （未加论文式 7 的 L1 跨度惩罚与随机缩短正则——外部训练循环固定、只按任务交叉熵训练；e_i 通过软掩码拿到梯度。）
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, L=32.0, R=2.0):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.L, self.R = float(L), float(R)
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.w = nn.Parameter(torch.zeros(n_in))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)  # (B,hh,t,key)
        e = self.L * torch.sigmoid(torch.einsum("btc,c->bt", x, self.w) + self.b)  # (B,T)
        idx = torch.arange(T, device=x.device)
        dist = (idx[:, None] - idx[None, :]).float()                      # (t, key) = t - i
        r = e[:, None, :] - dist[None, :, :]                              # (B,t,key)
        m = torch.clamp(1.0 + r / self.R, min=0.0, max=1.0)               # (B,t,key)
        m = m[:, None, :, :]                                              # (B,1,t,key)
        mlog = torch.log(m + 1e-8)
        mlog = mlog.masked_fill(m <= 0.0, float("-inf"))
        causal = idx[None, :] > idx[:, None]                              # key > t
        logits = logits + mlog
        logits = logits.masked_fill(causal[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        att = att / (att.sum(dim=-1, keepdim=True) + 1e-9)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class AdaptiveSpanAttention(nn.Module):
    """Adaptive Attention Span（§4hi，Sukhbaatar et al. 2019，1905.10650）：每头学一个注意力跨度，距离越远权重线性衰减。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128；
    每头一个可学习跨度 s_h = S·σ(a_h) ∈ [0, S]（S=32，a_h 初值 0 → s_h=16）；
    距离 d = t − i 的软掩码 m_{t,i} = clamp(1 − d/s_h, 0, 1)；a'_{t,i} ∝ m_{t,i}·exp(logits_{t,i})（m=0 置 -inf），因果 mask 同前；
    o_t = Σ a' v_i → 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, S=32.0):
        super().__init__()
        self.H, self.heads, self.S = H, int(heads), float(S)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.span_logit = nn.Parameter(torch.zeros(self.heads))

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        s = self.S * torch.sigmoid(self.span_logit)               # (hh,)
        idx = torch.arange(T, device=x.device)
        dist = (idx[:, None] - idx[None, :]).float()              # (t, key)
        m = torch.clamp(1.0 - dist[None, :, :] / s[:, None, None], min=0.0, max=1.0)  # (hh,t,key)
        mlog = torch.log(m + 1e-8).masked_fill(m <= 0.0, float("-inf"))
        logits = logits + mlog[None, :, :, :]
        causal = idx[None, :] > idx[:, None]
        logits = logits.masked_fill(causal[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LSHAttention(nn.Module):
    """LSH 局部敏感哈希注意力（§4hj，Kitaev, Kaiser & Levskaya 2020，2001.04451 的 Reformer LSH attention）：只对同哈希桶内的 key 做注意力。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；每头随机超平面哈希：h(x) = argmax([x·R, −x·R]) ∈ {0..b−1}（b=4，R 固定随机 d×b/2 矩阵）；
    query t 只 attend 与自身哈希相同的 key i（且 i≤t 因果；自身 key 始终允许以防空桶）；
    logits = q·k/√128，mask 其余 -inf，softmax → V → 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, buckets=4, seed=1234):
        super().__init__()
        self.H, self.heads, self.buckets = H, int(heads), int(buckets)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        gen = torch.Generator().manual_seed(seed)
        R = torch.randn(self.heads, self.d, self.buckets // 2, generator=gen)
        self.register_buffer("R", R)

    def _hash(self, z):
        # z: (B,T,hh,dd) -> (B,hh,T) bucket ids
        u = torch.einsum("bthd,hdc->bthc", z, self.R)
        h = torch.cat([u, -u], dim=-1)
        return h.argmax(dim=-1).permute(0, 2, 1)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        hq = self._hash(q)
        hk = self._hash(k)
        same = hq[:, :, :, None] == hk[:, :, None, :]        # (B,hh,Tq,Tk)
        idx = torch.arange(T, device=x.device)
        causal = idx[None, :] <= idx[:, None]
        eye = torch.eye(T, dtype=torch.bool, device=x.device)
        allow = (same & causal[None, None]) | eye[None, None]
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        logits = logits.masked_fill(~allow, float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class BigBirdLite(nn.Module):
    """BigBird-lite 稀疏注意力（§4hk，Zaheer et al. 2020，2007.14062）：滑窗 + 全局 token + 随机边的因果稀疏注意力。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128；
    query t 允许的 key（均满足 i≤t 因果）：局部窗口 w=4 内（i ∈ [t−3, t]）+ 全局 token i=0 + 随机边（每个 query 随机 2 条，固定随机种子 1234 生成 allow 掩码，maxT=32 截取）；
    其余位置 −inf，softmax → V → 拼接 → W_o。参数 1350656（dense 1148928 的约 1.18 倍）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, w=4, rnd=2, maxT=32, seed=1234):
        super().__init__()
        self.H, self.heads, self.w, self.maxT = H, int(heads), int(w), int(maxT)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        idx = torch.arange(self.maxT)
        causal = idx[None, :] <= idx[:, None]
        local = (idx[None, :] > idx[:, None] - self.w) & causal
        glob = (idx[None, :] == 0) & True
        gen = torch.Generator().manual_seed(seed)
        r = torch.rand(self.maxT, self.maxT, generator=gen)
        p_rand = torch.where(causal, rnd / torch.clamp(idx[:, None].float(), min=1.0), torch.zeros(1))
        rnd_mask = (r < p_rand) & causal
        allow = local | glob | rnd_mask
        allow = allow | torch.eye(self.maxT, dtype=torch.bool)
        self.register_buffer("allow", allow)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        allow = self.allow[:T, :T]
        logits = logits.masked_fill(~allow[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class UniversalTransformerLite(nn.Module):
    """Universal Transformer-lite（§4hl，Dehghani et al. 2018，1807.03819）：权重共享的深度循环注意力（同一注意力块重复 2 步）。

    内部宽 512、4 头 d=128；h_0 = emb(x)（Linear n_in→512）；
    对 l = 1, 2（同一组 Wq/Wk/Wv/Wo）：a = Attn(h_{l−1})（因果 softmax），h_l = h_{l−1} + W_o(a)；
    y_t = W_out(h_2)（512 → 1024）。2 步共享同一块权重（参数量与 1 层相同），1 层残差无归一化。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, d=512, heads=4, steps=2):
        super().__init__()
        self.H, self.d, self.heads, self.steps = H, int(d), int(heads), int(steps)
        self.hd = self.d // self.heads
        self.emb = nn.Linear(n_in, self.d)
        self.Wq = nn.Linear(self.d, self.d)
        self.Wk = nn.Linear(self.d, self.d)
        self.Wv = nn.Linear(self.d, self.d)
        self.Wo = nn.Linear(self.d, self.d)
        self.Wout = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.hd
        h = self.emb(x)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        for _ in range(self.steps):
            q = self.Wq(h).view(B, T, hh, dd)
            k = self.Wk(h).view(B, T, hh, dd)
            v = self.Wv(h).view(B, T, hh, dd)
            logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
            logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
            att = torch.softmax(logits, dim=-1)
            a = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.d)
            h = h + self.Wo(a)
        Y = self.Wout(h)
        return [Y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class RoutingAttention(nn.Module):
    """Routing Transformer-lite（§4hm，Roy et al. 2021，2003.05997）：按内容聚类路由的稀疏注意力（每头 K=4 个可学习聚类中心）。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；每头 K=4 个可学习聚类中心 C ∈ R^{4×128}（随机初始化后 L2 归一化）；
    query 按 cosine(q, C) 取 argmax 得簇号，key 按 cosine(k, C) 取 argmax 得簇号；
    query t 只 attend 同簇（且 i≤t 因果；自身 key 始终允许以防空簇）；logits = q·k/√128，其余 −inf，softmax → V → 拼接 → W_o。
    （简化：静态可学习中心，非论文的在线 k-means EMA 更新。）
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, clusters=4):
        super().__init__()
        self.H, self.heads, self.K = H, int(heads), int(clusters)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)
        self.C = nn.Parameter(torch.randn(self.heads, self.K, self.d) * 0.05)

    def _assign(self, z):
        zn = torch.nn.functional.normalize(z, dim=-1)
        cn = torch.nn.functional.normalize(self.C, dim=-1)
        sim = torch.einsum("bthd,hkd->bthk", zn, cn)
        return sim.argmax(dim=-1)  # (B,T,hh)

    def _ema_update(self, z, a):
        with torch.no_grad():
            oh = torch.nn.functional.one_hot(a, self.K).float()      # (B,T,hh,K)
            cnt = oh.sum(dim=(0, 1))                                 # (hh,K)
            sums = torch.einsum("bthk,bthd->hkd", oh, z.detach())    # (hh,K,d)
            means = sums / cnt.clamp(min=1).unsqueeze(-1)
            upd = 0.9 * self.C.data + 0.1 * means
            self.C.data.copy_(torch.where((cnt > 0).unsqueeze(-1), upd, self.C.data))

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        aq = self._assign(q)   # (B,T,hh)
        ak = self._assign(k)
        self._ema_update(q, aq)
        self._ema_update(k, ak)
        aq = aq.permute(0, 2, 1)  # (B,hh,Tq)
        ak = ak.permute(0, 2, 1)  # (B,hh,Tk)
        same = aq[:, :, :, None] == ak[:, :, None, :]
        idx = torch.arange(T, device=x.device)
        causal = idx[None, :] <= idx[:, None]
        eye = torch.eye(T, dtype=torch.bool, device=x.device)
        allow = (same & causal[None, None]) | eye[None, None]
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        logits = logits.masked_fill(~allow, float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SigmoidAttention(nn.Module):
    """Sigmoid Attention（§4hn，Ramapuram et al. 2024，2409.04431）：用逐元素 sigmoid 替换 softmax 的行归一化。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128；s_{ij} = σ(logits_{ij} + b)，b = −log(T)（论文推荐的序长偏置）；
    因果 mask：j>i 置 0；输出 o_i = Σ_j s_{ij} v_j（无行归一化，论文式 3/4 的因果版）→ 拼接 → W_o。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        b = -math.log(float(T))
        s = torch.sigmoid(logits + b)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        s = s.masked_fill(mask[None, None, :, :], 0.0)
        o = torch.einsum("bhij,bjhd->bihd", s, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class OmegaNetLite(nn.Module):
    """OmegaNet / Atlas-lite（§4ho，Behrouz et al. 2025，2505.23735）：滑动窗口 Omega 规则的线性快权重记忆。

    线性记忆 W ∈ R^{128×128}（行=value、列=key，初值 0）；k_t = W_K x_t，v_t = W_V x_t，q_t = W_Q x_t（d=128）；
    窗口 c=8：每步对最近 c 个 (k,v) 的 L2 重建损失求和后做一步梯度下降（论文式 8/15）：
    g_t = Σ_{i=t−c+1}^{t} (W_{t−1} k_i − v_i) k_iᵀ；
    W_t = α_t W_{t−1} − η_t g_t，α_t = σ(W_α x_t)、η_t = σ(W_η x_t)（标量门，输入依赖）；
    o_t = W_t q_t，y_t = W_O o_t。
    （简化：线性记忆 d=128、无多项式特征 φ、普通梯度下降而非 Muon/Newton-Schulz、标量门而非逐维。）
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=None, d=128, c=8):
        super().__init__()
        self.H, self.d, self.c = H, int(d), int(c)
        self.WK = nn.Linear(n_in, self.d)
        self.WV = nn.Linear(n_in, self.d)
        self.WQ = nn.Linear(n_in, self.d)
        self.WA = nn.Linear(n_in, 1)
        self.WE = nn.Linear(n_in, 1)
        self.WO = nn.Linear(self.d, H)

    def forward(self, x):
        B, T, _ = x.shape
        d, c = self.d, self.c
        k = self.WK(x)
        v = self.WV(x)
        q = self.WQ(x)
        alpha = torch.sigmoid(self.WA(x))   # (B,T,1)
        eta = torch.sigmoid(self.WE(x))     # (B,T,1)
        W = torch.zeros(B, d, d, device=x.device)
        hist = []
        out = []
        for t in range(T):
            hist.append((k[:, t], v[:, t]))
            if len(hist) > c:
                hist = hist[-c:]
            Kwin = torch.stack([h[0] for h in hist], dim=1)   # (B,m,d)
            Vwin = torch.stack([h[1] for h in hist], dim=1)
            pred = torch.einsum("bij,bmj->bmi", W, Kwin)
            err = pred - Vwin
            grad = torch.einsum("bmi,bmj->bij", err, Kwin)
            W = alpha[:, t, :, None] * W - eta[:, t, :, None] * grad
            o = torch.einsum("bij,bj->bi", W, q[:, t])
            out.append(self.WO(o))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class SinkhornAttention(nn.Module):
    """Sinkhorn 注意力（§4hp，Tay et al. 2020，2002.11296 "Sparse Sinkhorn Attention" 的简化无排序版）：

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；logits = q·k/√128，因果 mask（未来 -inf）；
    M = exp(logits − rowmax)（因果 mask 外为 0）；做 3 轮 Sinkhorn 交替归一化（行归一化 → 列归一化，均只在下三角非零项内），
    最后再行归一化使每行和为 1；att @ V → 拼接 → W_o。
    （说明：列归一化会用到行 i≥j 的 query——都是 ≤ 当前读出的最后一个位置的 token；只读出最后一个位置时无未来信息，但中间位置的表示不是严格因果的。
      原论文的 block 排序网络 / 分块 Sinkhorn 未实现，只保留「Sinkhorn 归一化」本身。）
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8, iters=3):
        super().__init__()
        self.H, self.heads, self.iters = H, int(heads), int(iters)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        mx = logits.max(dim=-1, keepdim=True).values
        M = torch.exp(logits - mx)
        M = M.masked_fill(mask[None, None, :, :], 0.0)
        for _ in range(self.iters):
            M = M / (M.sum(dim=-1, keepdim=True) + 1e-9)
            M = M / (M.sum(dim=-2, keepdim=True) + 1e-9)
        att = M / (M.sum(dim=-1, keepdim=True) + 1e-9)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class GatedValueAttention(nn.Module):
    """Gated Attention 的 G2 变体（§4hq，Qiu et al. 2025，2505.06708）：门乘在 value 输出上（进注意力之前）而非 SDPA 输出之后。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；门 g_t = σ(W_gate x_t) ∈ (0,1)^{H}（逐通道，即每头 128 个元素级门）；
    v'_t = g_t ⊙ v_t；因果 softmax 注意力用 v' 做 value（logits = q·k/√128）→ 拼接 → W_o（输出端不再乘门，论文 G2 位置）。
    即 Qiu et al. 2025 Eq. 5 Y' = Y ⊙ σ(XW_θ) 的「G2 位置、elementwise、multiplicative、sigmoid」。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wgate = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        g = torch.sigmoid(self.Wgate(x)).view(B, T, hh, dd)
        v = v * g
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class PoolFormerLite(nn.Module):
    """PoolFormer / MetaFormer-lite（§4hr，Yu et al. 2021，2111.11418）：无参数因果均值池化做 token mixing + 残差。

    X = emb(x)（Linear n_in→H=1024）；因果累计均值 U_t = (1/(t+1)) Σ_{s≤t} X_s；
    残差 Y_t = X_t + U_t（MetaFormer 块 Y = TokenMixer(Norm(X)) + X 的去 Norm、去 MLP 简化版）；y_t = Y_t。
    参数 100352（dense 1148928 的约 1/11，只有输入嵌入）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None):
        super().__init__()
        self.H = H
        self.emb = nn.Linear(n_in, H)

    def forward(self, x):
        B, T, _ = x.shape
        X = self.emb(x)
        cs = torch.cumsum(X, dim=1)
        denom = torch.arange(1, T + 1, device=x.device, dtype=X.dtype).view(1, T, 1)
        U = cs / denom
        Y = X + U
        return [Y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class GatedQueryAttention(nn.Module):
    """Gated Attention 的 Q-gate 变体（§4ht，Qiu et al. 2025，2505.06708）：门乘在 query 上（进点积前，G3/G4 位置的 Q 门）。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；门 g_t = σ(W_gate x_t) ∈ (0,1)^{1024}（逐通道，即每头 128 个元素级门）；
    q'_t = g_t ⊙ q_t；因果 softmax 注意力用 q' 与 k 做点积（logits = q'·k/√128）→ V → 拼接 → W_o。
    即 Qiu et al. 2025 Eq. 5 的「Q 位置、elementwise、multiplicative、sigmoid」（§4gj 测 G1 SDPA 输出门、§4hq 测 G2 value 门）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wgate = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        g = torch.sigmoid(self.Wgate(x)).view(B, T, hh, dd)
        q = q * g
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ConvMixerLite(nn.Module):
    """ConvMixer-lite（§4hu，Trockman & Kolter 2022，2201.09792）：深度可分离因果卷积 mix 空间 + 逐点卷积 mix 通道。

    X = emb(x)（Linear n_in→1024）；因果深度卷积 Conv1d(1024→1024, k=20, groups=1024)（padding 左补 k−1）→ GELU → + X（残差）；
    逐点混合：Linear(1024→1024) → GELU；y_t = Z_t（1024 维）。参数 1171456（dense 1148928 的约 1.02 倍）。
    （简化：无 BatchNorm；k=20 以覆盖 T≤19。）
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, k=20):
        super().__init__()
        self.H, self.k = H, int(k)
        self.emb = nn.Linear(n_in, H)
        self.dw = nn.Conv1d(H, H, self.k, groups=H)
        self.pw = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        X = self.emb(x)
        u = X.transpose(1, 2)
        up = torch.nn.functional.pad(u, (self.k - 1, 0))
        c = self.dw(up)[:, :, :T].transpose(1, 2)
        y1 = torch.nn.functional.gelu(c) + X
        z = torch.nn.functional.gelu(self.pw(y1))
        return [z[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class GatedKeyAttention(nn.Module):
    """Gated Attention 的 K-gate 变体（§4hv，Qiu et al. 2025，2505.06708）：门乘在 key 上（进点积前）。

    8 头、每头 d=128；q,k,v = Wq/Wk/Wv x；门 g_t = σ(W_gate x_t) ∈ (0,1)^{1024}（逐通道，即每头 128 个元素级门）；
    k'_t = g_t ⊙ k_t；因果 softmax 注意力用 q 与 k' 做点积（logits = q·k'/√128）→ V → 拼接 → W_o。
    即 Qiu et al. 2025 Eq. 5 的「K 位置、elementwise、multiplicative、sigmoid」（§4gj 测 G1 SDPA 输出门、§4hq 测 G2 value 门、§4ht 测 Q 门）。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=8):
        super().__init__()
        self.H, self.heads = H, int(heads)
        self.d = H // self.heads
        self.Wq = nn.Linear(n_in, H)
        self.Wk = nn.Linear(n_in, H)
        self.Wv = nn.Linear(n_in, H)
        self.Wgate = nn.Linear(n_in, H)
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        hh, dd = self.heads, self.d
        q = self.Wq(x).view(B, T, hh, dd)
        k = self.Wk(x).view(B, T, hh, dd)
        v = self.Wv(x).view(B, T, hh, dd)
        g = torch.sigmoid(self.Wgate(x)).view(B, T, hh, dd)
        k = k * g
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None, :, :], float("-inf"))
        att = torch.softmax(logits, dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, T, self.H)
        y = self.Wo(o)
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class MLPMixerLite(nn.Module):
    """MLP-Mixer-lite（§4hw，Tolstikhin et al. 2021，2105.01601）：因果 token-mixing MLP + channel-mixing MLP。

    X = emb(x)（Linear n_in→1024）；
    ① token-mixing MLP（跨位置、跨通道共享权）：LN(X) → 左零填充到 Tmax=24 → 按通道做 (B,H,Tmax) 上/下三角掩码的两层线性
       W1（Tmax×Tmax，下三角掩码）→ GELU → W2（Tmax×Tmax，下三角掩码）→ 截回 T 位 → 残差 U = X + out；
    ② channel-mixing MLP（逐 token）：LN(U) → Linear(1024→1024) → GELU → Linear(1024→1024) → 残差 Y = U + out；y_t = Y_t。
    因果性由 token-mixing 的权重下三角掩码保证；LayerNorm 在通道维（Mixer 的 norm 轴），不跨时间。无 dropout。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, tmax=24):
        super().__init__()
        self.H = H
        self.tmax = int(tmax)
        self.emb = nn.Linear(n_in, H)
        self.ln1 = nn.LayerNorm(H)
        self.tm1 = nn.Linear(self.tmax, self.tmax)
        self.tm2 = nn.Linear(self.tmax, self.tmax)
        self.ln2 = nn.LayerNorm(H)
        self.cm1 = nn.Linear(H, H)
        self.cm2 = nn.Linear(H, H)
        self.register_buffer("causal_mask", torch.tril(torch.ones(self.tmax, self.tmax)))

    def forward(self, x):
        B, T, _ = x.shape
        X = self.emb(x)
        z = self.ln1(X)
        zp = torch.cat([z, z.new_zeros(B, self.tmax - T, self.H)], dim=1)
        zt = zp.transpose(1, 2)
        w1 = self.tm1.weight * self.causal_mask
        h = torch.nn.functional.gelu(torch.matmul(zt, w1.t()) + self.tm1.bias)
        w2 = self.tm2.weight * self.causal_mask
        u = torch.nn.functional.gelu(torch.matmul(h, w2.t()) + self.tm2.bias)
        U = X + u.transpose(1, 2)[:, :T, :]
        Y = U + self.cm2(torch.nn.functional.gelu(self.cm1(self.ln2(U))))
        return [Y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class DenseSynthAttention(nn.Module):
    """Dense Synthesizer-lite（§4hx，Tay et al. 2021，2005.00743）：不用 Q·K 点积，直接由每个 token 的 MLP 合成注意力权重。

    X = emb(x)（Linear n_in→1024）；4 头、每头 d=256；每头：
    B_{t,h} = W2_h(ReLU(W1_h(X_t))) ∈ R^{Tmax}（W1: 1024→128，W2: 128→Tmax=24）；
    取前 T 列、上三角（s>t）掩 -inf 后 softmax 沿 s 得 att ∈ R^{T×T}；
    v_h = Wv_h(X)（1024→256）；o_h = att @ v_h；拼接 4 头 → Wo（1024→1024）；y_t = Y_t。
    无 query/key、无点积（Eq. 3 的因果版）；参数 2736736。
    """

    fam = "conv"

    def __init__(self, n_in, H, lam=None, heads=4, dmid=128, tmax=24):
        super().__init__()
        self.H, self.heads, self.d = H, int(heads), H // int(heads)
        self.tmax = int(tmax)
        self.emb = nn.Linear(n_in, H)
        self.W1 = nn.ModuleList([nn.Linear(H, dmid) for _ in range(self.heads)])
        self.W2 = nn.ModuleList([nn.Linear(dmid, self.tmax) for _ in range(self.heads)])
        self.Wv = nn.ModuleList([nn.Linear(H, self.d) for _ in range(self.heads)])
        self.Wo = nn.Linear(H, H)

    def forward(self, x):
        B, T, _ = x.shape
        X = self.emb(x)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        outs = []
        for h in range(self.heads):
            logits = self.W2[h](torch.relu(self.W1[h](X)))[:, :, :T]
            logits = logits.masked_fill(mask[None, :, :], float("-inf"))
            att = torch.softmax(logits, dim=-1)
            vh = self.Wv[h](X)
            outs.append(torch.einsum("bts,bsd->btd", att, vh))
        y = self.Wo(torch.cat(outs, dim=-1))
        return [y[:, t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class ParallelSSM(nn.Module):
    """时间并行 SSM：Hillis-Steele 前缀扫描（§4bj）。

    与 §4bf 的 ssm@1 同参数、同递推：h_t = A·h_{t-1} + B·x_t（A 对角）。
    差别只在算法：顺序循环 T 步 vs 并行扫描 O(log T) 深度。
    扫描：seq[d:] += A^d * seq[:-d], d = 1,2,4,...
    """

    fam = "ssm"

    def __init__(self, n_in, H, decay=0.9, f_target=None):
        super().__init__()
        self.H = H
        self.logA = nn.Parameter(torch.full((H,), math.log(float(decay))))
        self.B = nn.Linear(n_in, H)

    def forward(self, x):
        Bn, T, _ = x.shape
        u = self.B(x)                                  # (Bn, T, H)
        A = torch.exp(self.logA)
        seq = u.transpose(0, 1).contiguous()           # (T, Bn, H)
        d = 1
        while d < T:
            shift = torch.zeros_like(seq)
            shift[d:] = seq[:-d] * (A ** d)
            seq = seq + shift
            d *= 2
        return [seq[t] for t in range(T)]

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


class LogDomainRNN(nn.Module):
    """对数域 hidden 状态（§4bf）：h_t = lam*h_{t-1} + softplus(W_in x_t)，以 z = log h 存储。

    与 Clockwork/Zoneout/Skip/Delta/suRNN 那族（都是「改哪些神经元被改写」）不同：
    这里不改更新集合，改的是**状态本身的数值表示**——加法用 logaddexp，乘法变加法。
    状态恒正，所以表达力受限；这是一次「换数值域能不能救稠密 RNN」的检验。
    """

    fam = "rnn"

    def __init__(self, n_in, H, lam=0.9):
        super().__init__()
        self.H = H
        self.W_in = nn.Linear(n_in, H)
        self.register_buffer("loga", torch.tensor(math.log(float(lam))))

    def forward(self, x):
        B, T, _ = x.shape
        z = torch.full((B, self.H), -30.0, device=x.device)   # log h0, h0 ≈ 0
        out = []
        for t in range(T):
            u = F.softplus(self.W_in(x[:, t])) + 1e-8
            z = torch.logaddexp(z + self.loga, torch.log(u))
            out.append(torch.exp(z))
        return out

    def extra(self):
        return {"union_frac": 1.0, "pair_rate": 1.0}


def build(name, n_in, H, **kw):
    if name.startswith("densesynth"):
        return DenseSynthAttention(n_in, H, **kw), "conv"
    if name.startswith("mlpmixer"):
        return MLPMixerLite(n_in, H, **kw), "conv"
    if name.startswith("gatedk"):
        return GatedKeyAttention(n_in, H, **kw), "conv"
    if name.startswith("convmixer"):
        return ConvMixerLite(n_in, H, **kw), "conv"
    if name.startswith("gatedq"):
        return GatedQueryAttention(n_in, H, **kw), "conv"
    if name.startswith("poolformer"):
        return PoolFormerLite(n_in, H, **kw), "conv"
    if name.startswith("gatedv"):
        return GatedValueAttention(n_in, H, **kw), "conv"
    if name.startswith("sinkhorn"):
        return SinkhornAttention(n_in, H, **kw), "conv"
    if name.startswith("omega"):
        return OmegaNetLite(n_in, H, **kw), "rnn"
    if name.startswith("sigmoidattn"):
        return SigmoidAttention(n_in, H, **kw), "conv"
    if name.startswith("routing"):
        return RoutingAttention(n_in, H, **kw), "conv"
    if name.startswith("ut"):
        return UniversalTransformerLite(n_in, H, **kw), "conv"
    if name.startswith("bigbird"):
        return BigBirdLite(n_in, H, **kw), "conv"
    if name.startswith("lsh"):
        return LSHAttention(n_in, H, **kw), "conv"
    if name.startswith("attspan"):
        return AdaptiveSpanAttention(n_in, H, **kw), "conv"
    if name.startswith("expirespan"):
        return ExpireSpanAttention(n_in, H, **kw), "conv"
    if name.startswith("dynconv"):
        return DynamicConvLite(n_in, H, **kw), "conv"
    if name.startswith("perceiver"):
        return PerceiverLite(n_in, H, **kw), "conv"
    if name.startswith("compressive"):
        return CompressiveLite(n_in, H, **kw), "conv"
    if name.startswith("sinklogit"):
        return SinkAttention(n_in, H, **kw), "conv"
    if name.startswith("cfc"):
        return CfCNet(n_in, H, **kw), "rnn"
    if name.startswith("s5"):
        return S5Lite(n_in, H, **kw), "ssm"
    if name.startswith("transxl"):
        return TransformerXLLite(n_in, H, **kw), "conv"
    if name.startswith("aft"):
        return AFTNet(n_in, H, **kw), "conv"
    if name.startswith("rebased"):
        return ReBasedNet(n_in, H, **kw), "rnn"
    if name.startswith("feedback"):
        return FeedbackTransformerLite(n_in, H, **kw), "conv"
    if name.startswith("kda"):
        return KDANet(n_in, H, **kw), "rnn"
    if name.startswith("miras"):
        return MirasYaad(n_in, H, **kw), "rnn"
    if name.startswith("softcap"):
        return SoftCapAttention(n_in, H, **kw), "conv"
    if name.startswith("hedgehog"):
        return HedgehogNet(n_in, H, **kw), "rnn"
    if name.startswith("transblock"):
        return TransformerBlockLite(n_in, H, **kw), "conv"
    if name.startswith("rwkv7"):
        return RWKV7Lite(n_in, H, **kw), "rnn"
    if name.startswith("entmax"):
        return EntmaxAttention(n_in, H, **kw), "conv"
    if name.startswith("samba"):
        return SambaHybrid(n_in, H, **kw), "conv"
    if name.startswith("hymba"):
        return HymbaLite(n_in, H, **kw), "conv"
    if name.startswith("sparsemax"):
        return SparsemaxAttention(n_in, H, **kw), "conv"
    if name.startswith("qknorm"):
        return QKNormAttention(n_in, H, **kw), "conv"
    if name.startswith("loglin"):
        return LogLinearAttn(n_in, H, **kw), "rnn"
    if name.startswith("gatedattn"):
        return GatedAttentionNet(n_in, H, **kw), "conv"
    if name.startswith("moba"):
        return MoBAAttention(n_in, H, **kw), "conv"
    if name.startswith("nsa"):
        return NativeSparseAttn(n_in, H, **kw), "conv"
    if name.startswith("stick"):
        return StickBreakAttention(n_in, H, **kw), "conv"
    if name.startswith("monarch"):
        return MonarchRNN(n_in, H, **kw), "rnn"
    if name.startswith("titans"):
        return TitansNet(n_in, H, **kw), "rnn"
    if name.startswith("tttlin_mb"):
        return TTTLinearNet(n_in, H, mode="minibatch", **kw), "rnn"
    if name.startswith("tttlin"):
        return TTTLinearNet(n_in, H, mode="online", **kw), "rnn"
    if name.startswith("mingru"):
        return MinGRUNet(n_in, H, **kw), "rnn"
    if name.startswith("diffattn"):
        return DiffAttnNet(n_in, H, **kw), "conv"
    if name.startswith("swa"):
        return SWAAttention(n_in, H, **kw), "conv"
    if name.startswith("mega_noema"):
        return MegaNet(n_in, H, mode="noema", **kw), "conv"
    if name.startswith("mega_norel"):
        return MegaNet(n_in, H, mode="norel", **kw), "conv"
    if name.startswith("mega_nogamma"):
        return MegaNet(n_in, H, mode="nogamma", **kw), "conv"
    if name.startswith("mega_noupdate"):
        return MegaNet(n_in, H, mode="noupdate", **kw), "conv"
    if name.startswith("mega"):
        return MegaNet(n_in, H, **kw), "conv"
    if name.startswith("gqa"):
        return GQAAttention(n_in, H, **kw), "conv"
    if name.startswith("mqa"):
        return MQAAttention(n_in, H, **kw), "conv"
    if name.startswith("mla"):
        return MLAAttention(n_in, H, **kw), "conv"
    if name.startswith("based"):
        return BasedNet(n_in, H, **kw), "conv"
    if name.startswith("hgrn2"):
        return HGRN2Net(n_in, H, **kw), "rnn"
    if name.startswith("sinpe"):
        return SinusoidAttn(n_in, H, **kw), "conv"
    if name.startswith("conformer"):
        return ConformerNet(n_in, H, **kw), "conv"
    if name.startswith("relpos"):
        return RelPosAttention(n_in, H, **kw), "conv"
    if name.startswith("idrop"):
        return InputDropRNN(n_in, H, **kw), "rnn"
    if name.startswith("synth"):
        return SynthRNN(n_in, H, **kw), "conv"
    if name.startswith("alibi"):
        return ALiBiAttention(n_in, H, **kw), "conv"
    if name.startswith("gau"):
        return GAUNet(n_in, H, **kw), "conv"
    if name.startswith("irnn"):
        return IRNNNet(n_in, H, **kw), "rnn"
    if name.startswith("moernn"):
        return MoERNNet(n_in, H, **kw), "rnn"
    if name.startswith("antisym"):
        return AntisymRNN(n_in, H, **kw), "rnn"
    if name.startswith("janet"):
        return JANETNet(n_in, H, **kw), "rnn"
    if name.startswith("performer"):
        return PerformerNet(n_in, H, **kw), "conv"
    if name.startswith("dropconn10"):
        return DropConnectRNN(n_in, H, drop=0.1), "rnn"
    if name.startswith("dropconn"):
        return DropConnectRNN(n_in, H, **kw), "rnn"
    if name.startswith("wnoise"):
        return NoisyWeightRNN(n_in, H, **kw), "rnn"
    if name.startswith("mogrify"):
        return MogrifierLSTMNet(n_in, H, **kw), "rnn"
    if name.startswith("cosformer"):
        return CosFormerNet(n_in, H, **kw), "conv"
    if name.startswith("gmlp"):
        return CausalGMLP(n_in, H, **kw), "conv"
    if name.startswith("hyena"):
        return HyenaNet(n_in, H, **kw), "rnn"
    if name.startswith("onlstm"):
        return ONLSTMNet(n_in, H, **kw), "rnn"
    if name.startswith("lru"):
        return LRUNet(n_in, H, **kw), "rnn"
    if name.startswith("ropeattn"):
        return RoPEAttention(n_in, H, **kw), "rnn"
    if name.startswith("fox"):
        return FoXAttention(n_in, H, **kw), "rnn"
    if name.startswith("hgrn"):
        return HGRUNet(n_in, H, **kw), "rnn"
    if name.startswith("linattn"):
        return LinearAttnRNN(n_in, H, **kw), "rnn"
    if name.startswith("h3"):
        return H3RNN(n_in, H, **kw), "rnn"
    if name.startswith("retnet"):
        return RetentionRNN(n_in, H, **kw), "rnn"
    if name.startswith("mlstmx"):
        return MLSTMMatrix(n_in, H, **kw), "rnn"
    if name.startswith("rwkv"):
        return RWKVNet(n_in, H, **kw), "rnn"
    if name.startswith("slstm"):
        return SLSTMNet(n_in, H, **kw), "rnn"
    if name.startswith("lipsch"):
        return LipschitzRNN(n_in, H, **kw), "rnn"
    if name.startswith("kron"):
        return KronRNN(n_in, H, **kw), "rnn"
    if name.startswith("lmu"):
        return LMUNet(n_in, H, **kw), "rnn"
    if name.startswith("nested"):
        return NestedLSTM(n_in, H, **kw), "rnn"
    if name.startswith("phased"):
        return PhasedLSTM(n_in, H, **kw), "rnn"
    if name.startswith("fastrnn"):
        return FastRNN(n_in, H, **kw), "rnn"
    if name.startswith("noisyrnn"):
        return NoisyRNN(n_in, H, **kw), "rnn"
    if name.startswith("lifrnn"):
        return LIFRNN(n_in, H, **kw), "rnn"
    if name.startswith("quad2"):
        return Quad2RNN(n_in, H, **kw), "rnn"
    if name.startswith("msgrp"):
        return MSGroupRNN(n_in, H, **kw), "rnn"
    if name.startswith("mlstm"):
        return MLSTMNet(n_in, H, **kw), "rnn"
    if name.startswith("bnlstm"):
        return BNLSTM(n_in, H, **kw), "rnn"
    if name.startswith("lnlstm"):
        return LNLSTM(n_in, H, **kw), "rnn"
    if name.startswith("fastgrnn"):
        return FastGRNN(n_in, H, **kw), "rnn"
    if name.startswith("ligru"):
        return LiGRUNet(n_in, H, **kw), "rnn"
    if name.startswith("qrnn"):
        return QRNN(n_in, H, **kw), "rnn"
    if name.startswith("convrnn"):
        return ConvRNN(n_in, H, **kw), "rnn"
    if name.startswith("gatedconv"):
        return GatedConvNet(n_in, H, **kw), "conv"
    if name.startswith("oderk2"):
        return ODERK2(n_in, H, **kw), "rnn"
    if name.startswith("rhn"):
        return RHNNet(n_in, H, **kw), "rnn"
    if name.startswith("hwyrnn"):
        return HighwayRNN(n_in, H, **kw), "rnn"
    if name.startswith("causalconv"):
        return CausalConvNet(n_in, H, **kw), "conv"
    if name.startswith("dilrnn"):
        d = int(name.split("@")[1]) if "@" in name else 2
        return DilRNN(n_in, H, d=d, **kw), "rnn"
    if name.startswith("peep"):
        return PeepholeLSTM(n_in, H, **kw), "rnn"
    if name.startswith("cifg"):
        return CIFGNet(n_in, H, **kw), "rnn"
    if name.startswith("mambalite"):
        return MambaLite(n_in, H, **kw), "ssm"
    if name.startswith("sarnn"):
        return SelfAttnRNN(n_in, H, **kw), "rnn"
    if name.startswith("ltc2"):
        return LTC2Net(n_in, H, **kw), "rnn"
    if name.startswith("gla"):
        d = int(name.split("@")[1]) if "@" in name else 64
        return GLANet(n_in, H, d=d, **kw), "mem"
    if name.startswith("rglru"):
        return RGLRU(n_in, H, **kw), "ssm"
    if name.startswith("mgu"):
        return MGUNet(n_in, H, **kw), "rnn"
    if name.startswith("mirnn"):
        return MIRNN(n_in, H, **kw), "rnn"
    if name.startswith("sru"):
        return SRUNet(n_in, H, **kw), "rnn"
    if name.startswith("dense2"):
        return Dense2RNN(n_in, H, **kw), "rnn"
    if name.startswith("imrn"):
        return IMRNN(n_in, H, **kw), "rnn"
    if name.startswith("scalssm"):
        return ScalSSM(n_in, H, **kw), "ssm"
    if name.startswith("orthrnn"):
        return OrthoRNN(n_in, H, **kw), "rnn"
    if name.startswith("wnrnn"):
        return WNRNN(n_in, H, **kw), "rnn"
    if name.startswith("recdrop"):
        p = float(name.split("@")[1]) if "@" in name else 0.1
        return RecDropRNN(n_in, H, p=p, **kw), "rnn"
    if name.startswith("mhssm"):
        G = int(name.split("@")[1]) if "@" in name else 4
        return MHSSM(n_in, H, G=G, **kw), "ssm"
    if name.startswith("posrnn"):
        return PosRNN(n_in, H, **kw), "rnn"
    if name.startswith("slotmem"):
        return SlotMemRNN(n_in, H, **kw), "mem"
    if name.startswith("gdn"):
        d = int(name.split("@")[1]) if "@" in name else 64
        return GatedDeltaNet(n_in, H, d=d, **kw), "mem"
    if name.startswith("ltc"):
        return LTCNet(n_in, H, **kw), "rnn"
    if name.startswith("binw"):
        return BinWRNN(n_in, H, **kw), "rnn"
    if name.startswith("prenorm"):
        return PreNormRNN(n_in, H, **kw), "rnn"
    if name.startswith("dualssm"):
        return DualSSM(n_in, H, **kw), "ssm"
    if name.startswith("dplr"):
        r = int(name.split("@")[1]) if "@" in name else 8
        return DPLRSSM(n_in, H, r=r, **kw), "ssm"
    if name.startswith("selwssm"):
        return SelWriteSSM(n_in, H, **kw), "ssm"
    if name.startswith("facrnn"):
        r = int(name.split("@")[1]) if "@" in name else 64
        return FacRNN(n_in, H, r=r, **kw), "rnn"
    if name.startswith("ilr"):
        return ILRRNN(n_in, H, **kw), "rnn"
    if name.startswith("quadssm"):
        return QuadSSM(n_in, H, **kw), "ssm"
    if name.startswith("linrnn"):
        return LinRNN(n_in, H, **kw), "rnn"
    if name.startswith("houser"):
        return HouseRNN(n_in, H, **kw), "rnn"
    if name.startswith("kwta"):
        K = int(name.split("@")[1]) if "@" in name else 64
        return KWTARNN(n_in, H, K=K, **kw), "rnn"
    if name.startswith("permrnn"):
        return PermRNN(n_in, H, **kw), "rnn"
    if name.startswith("specrnn"):
        return SpecRNN(n_in, H, **kw), "rnn"
    if name.startswith("resrnn"):
        return ResRNN(n_in, H, **kw), "rnn"
    if name.startswith("homeo"):
        return HomeoRNN(n_in, H, **kw), "rnn"
    if name.startswith("icgate"):
        return ICGateRNN(n_in, H, **kw), "rnn"
    if name.startswith("rotssm"):
        return RotSSM(n_in, H, **kw), "ssm"
    if name.startswith("reservoir"):
        return ReservoirRNN(n_in, H, **kw), "rnn"
    if name.startswith("indrnn"):
        return IndRNN(n_in, H, **kw), "rnn"
    if name.startswith("skewrnn"):
        return SkewRNN(n_in, H, **kw), "rnn"
    if name.startswith("hebb"):
        r = int(name.split("@")[1]) if "@" in name else 8
        return HebbRNN(n_in, H, r=r, **kw), "rnn"
    if name.startswith("mulrnn"):
        return MulRNN(n_in, H, **kw), "rnn"
    if name.startswith("normrnn"):
        return NormRNN(n_in, H, **kw), "rnn"
    if name.startswith("stagger"):
        G = int(name.split("@")[1]) if "@" in name else 8
        return StaggerRNN(n_in, H, G=G, **kw), "rnn"
    if name.startswith("reset"):
        period = int(name.split("@")[1]) if "@" in name else 4
        return ResetRNN(n_in, H, period=period, **kw), "rnn"
    if name.startswith("lagrnn"):
        return LagRNN(n_in, H, **kw), "rnn"
    if name.startswith("stgssm"):
        return StateGateSSM(n_in, H, **kw), "ssm"
    if name.startswith("lowrank"):
        rank = int(name.split("@")[1]) if "@" in name else 16
        return LowRankRNN(n_in, H, rank=rank, **kw), "rnn"
    if name.startswith("selssm"):
        return SelectiveSSM(n_in, H, **kw), "ssm"
    if name.startswith("parssm"):
        return ParallelSSM(n_in, H, **kw), "ssm"
    if name.startswith("slogrnnw"):
        return SignedLogRecurrentRNN(n_in, H, **kw), "rnn"
    if name.startswith("slogrnn"):
        return SignedLogRNN(n_in, H, **kw), "rnn"
    if name.startswith("logrnn"):
        return LogDomainRNN(n_in, H, **kw), "rnn"
    if name.startswith("zone"):
        p = float(name.split("@")[1]) if "@" in name else 0.9375
        return ZoneoutRNN(n_in, H, p=p, **kw), "event"
    if name.startswith("eventa"):
        K = int(name.split("@")[1]) if "@" in name else 8
        return EventArgmaxBlockRNN(n_in, H, K=K, **kw), "event"
    if name.startswith("eventr"):
        K = int(name.split("@")[1]) if "@" in name else 8
        return EventRandBlockRNN(n_in, H, K=K, **kw), "event"
    if name.startswith("relueventc"):
        K = int(name.split("@")[1]) if "@" in name else 16
        return ReluEventCyclicRNN(n_in, H, K=K, **kw), "event"
    if name.startswith("sparsegru"):
        K = int(name.split("@")[1]) if "@" in name else 16
        return SparseGRU(n_in, H, K=K, **kw), "rnn"
    if name.startswith("relu"):
        return ReluElmanRNN(n_in, H, **kw), "rnn"
    if name.startswith("ssm"):
        K = int(name.split("@")[1]) if "@" in name else 16
        return SparseSSM(n_in, H, K=K, **kw), "ssm"
    if name.startswith("halfh"):
        return HalfHiddenRNN(n_in, H, **kw), "rnn"
    if name.startswith("eventc2"):
        parts = name.split("@")[1].split("#")
        K = int(parts[0])
        gap = int(parts[1]) if len(parts) > 1 else 0
        return EventCyclic2Layer(n_in, H, K=K, phase_gap=gap, **kw), "event"
    if name.startswith("eventc"):
        K = int(name.split("@")[1]) if "@" in name else 8
        return EventCyclicRNN(n_in, H, K=K, **kw), "event"
    if name.startswith("eventm"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventMeanRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("eventl"):
        f = float(name.split("@")[1].split("#")[0]) if "@" in name else 0.002
        ev = int(name.split("#")[1]) if "#" in name else 4
        return EventLazyThrRNN(n_in, H, f_target=f, thr_every=ev, **kw), "event"
    if name.startswith("eventt"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventTensorRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("eventh"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventHistRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("eventn"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventNormRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("eventb"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventBalRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("eventg"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventGRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("eventq"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventQRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("evento"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventOptRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("eventx"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventFastRNN(n_in, H, f_target=f, exact_rate=True, **kw), "event"
    if name.startswith("eventf"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventFastRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("event"):
        f = float(name.split("@")[1]) if "@" in name else 0.05
        return EventRNN(n_in, H, f_target=f, **kw), "event"
    return ARCHS[name](n_in, H, **kw), ARCHS[name].fam
