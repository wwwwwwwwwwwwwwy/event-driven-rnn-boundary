"""models3：两个试图打破「精度 vs 算力」权衡的事件变体。

与 models2 一致的接口：
    forward(x: (B,T,n_in)) -> [hidden_t (B,H)] * T
    extra() -> {"union_frac": 活跃单元并集比例, "pair_rate": 每(样本,单元)放电率}
    build(name, n_in, H) -> (model, fam)
都是 hard mask 前向 + STE（straight-through）反向。

要解决的问题（models2.EventRNN 的失败模式）：
    全局 top-K 的放电率 f 是按 *单个 (样本,单元)* 定义的，但循环写入用的是
    batch 并集，并集 ≈ 1-(1-f)^B。f=0.2% 时 B=64 的并集约 10.5%，微基准有 3.5x，
    然而 v1 sweep 里 event@0.002 的 acc=0.047（机会线 1/16=0.0625），即精度崩溃：
    稀疏化把递推的输入也一起打没了（f 越小，每步能"回看"的状态越少）。

两个变体的差别只在"谁来兜住表征"：

1) HybridRNN —— 低秩恒开通路 + 事件稀疏高秩修正
   * 恒开低秩通路 rank r：作用于**稠密的膜电位**（不是稀疏的尖峰），因此与放电率
     无关，稀疏度再低也不会把通路打死；成本 ∝ 2·B·H·r，承担主要表征；
   * 事件高秩修正 (H, D)：只有本步活跃源单元的行被 gather（成本 ∝ B·k·D）；
     这一步才是"事件"部分，它给低秩通路补容量；
   * 参数：n_in·H+H + 2Hr + H·D。取 D = H-2r 时 **循环参数恰好等于 dense 的 H²**，
     r 用去的那部分从事件矩阵的行维度里扣，2r 个目的单元共享事件行（见 dest 缓冲）。
   * 预期：f 可以比 EventRNN 压得更低，而低秩通路兜住精度。

2) BlockEventRNN —— 块级激活
   * H 切成 G 块（块大小 s=H/G），用「块内 |膜电位| 的 batch 平均」做 saliency，
     选 top-Kg 块，块内所有单元一起更新（mask 在块内一致）；
   * 因为块级 mask 全 batch 共享，并集恰好是 Kg/G，不会像单元级那样膨胀到 1-(1-f)^B；
   * gather 一次搬 Kg·s·H 个元素（比单元级少很多次小 gather），固定开销摊薄，
     墙钟应更接近理论比 G/Kg。
   * 参数与 dense 完全相同（W_in + H×H）。

跑法（本文件也是自检脚本）：
    THREADS=2 python models3.py            # 形状/参数量自检
完整微基准 + 400 步烟测见 _bench3.py。

STE 的一个坑（实测，见 results/models3_smoke.json 的 microbench）：
    `m = soft - soft.detach() + hard` 里 soft 在前向被完全抵消，所以
    "阈值" theta 对输出和梯度都没有贡献（d m/d theta ≡ 0）——写成
    sigmoid((|u|-theta)/tau) 等于白加一个 (H,) 与 (B,H) 的广播项，
    反向还多一次 sum(0) 归约，H=512/B=64 时白烧 0.33 ms/T-step。
    本文件因此用标量温度：sigmoid(|u| / tau)。
"""
import math

import torch
import torch.nn as nn


class _SparseStats(nn.Module):
    """两个变体共用的稀疏度统计（只在 training 时记录，extra() 时平均并清零）。"""

    def _init_stats(self, H):
        self.H = H
        self.last_frac, self.last_pair, self.last_nnz = 1.0, 1.0, H
        self._nnz, self._pair = [], []

    def _flush_stats(self):
        if self._nnz:
            self.last_nnz = int(sum(self._nnz) / len(self._nnz))
            self.last_frac = self.last_nnz / float(self.H)
            self.last_pair = float(sum(self._pair) / len(self._pair))
        self._nnz, self._pair = [], []

    def extra(self):
        return {"union_frac": round(float(self.last_frac), 4),
                "pair_rate": round(float(self.last_pair), 5)}


class HybridRNN(_SparseStats):
    """dense 低秩通路（rank r，恒开）+ 事件稀疏高秩修正（只有活跃单元贡献）。"""
    fam = "hybrid"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, tau=0.1,
                 rank=None, ev_rows=None):
        super().__init__()
        self.H, self.lam, self.tau = H, lam, tau
        self.f_target = f_target
        r = int(rank) if rank is not None else max(1, H // 16)
        D = int(ev_rows) if ev_rows is not None else max(1, H - 2 * r)
        self.r, self.D = r, D

        self.W_in = nn.Linear(n_in, H)
        # 低秩通路：U(H,r)·V(r,H) 的元素尺度 ≈ 1.2/sqrt(H)，与 dense 的 W 同量级
        self.U = nn.Parameter(torch.randn(H, r) * (1.2 / math.sqrt(H)))
        self.V = nn.Parameter(torch.randn(r, H) * (1.0 / math.sqrt(r)))
        # 事件高秩修正：来源是活跃单元（gather 行），输出经 dest 映射到 H 个目的单元
        self.We = nn.Parameter(torch.randn(H, D) * (1.2 / math.sqrt(H)))
        self.register_buffer("dest", torch.arange(H) % D)
        self._init_stats(H)

    def recurrent_params(self):
        """循环部分参数量（不含 W_in / 读出）。dense 对照为 H*H。"""
        return 2 * self.H * self.r + self.H * self.D

    def forward(self, x):
        B, T, _ = x.shape
        u = torch.zeros(B, self.H, device=x.device)   # 膜电位（稠密，恒开）
        h = torch.zeros(B, self.H, device=x.device)   # 上一步尖峰（被 hard mask 稀疏化）
        # t=0 时 h≡0，事件通路贡献恒为零：给空索引跳过，别白跑一次全量 gather 乘
        idx = torch.zeros(0, dtype=torch.long, device=x.device)
        K = max(1, int(round(self.f_target * B * self.H)))
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            # 1) 恒开低秩通路：作用于稠密膜电位，rank r，成本 2*B*H*r
            u = u + (torch.tanh(u) @ self.V.t()) @ self.U.t()
            # 2) 事件稀疏高秩修正：只 gather 活跃源单元的行
            if idx.numel() > 0:
                corr = h.index_select(1, idx) @ self.We.index_select(0, idx)  # (B,D)
                u = u + corr.index_select(1, self.dest)                       # (B,H)
            # 3) 全局 top-K 放电（f_target 精确可控）+ STE
            a = u.abs()                               # 复用：阈值与 STE 共用一次 abs
            thr = a.flatten().kthvalue(a.numel() - K + 1).values
            hard = (a >= thr).float()
            soft = torch.sigmoid(a / self.tau)
            m = soft - soft.detach() + hard
            h = u * m                                 # 尖峰：下一步事件通路的输入
            out.append(u)                             # 隐藏 = 稠密膜电位（低秩通路承担表征）
            u = u * (1.0 - hard)                      # 已放电的清膜电位
            union = hard.sum(0) > 0
            idx = union.nonzero(as_tuple=False).flatten()
            if self.training:
                self._nnz.append(int(union.sum()))
                self._pair.append(float(hard.mean()))
        self._flush_stats()
        return out


class BlockEventRNN(_SparseStats):
    """H 分 G 块，块级激活，块内全更新。参数与 dense 相同。

    hidden 输出取稠密膜电位 u（读出层能看见全部单元），递推输入取稀疏尖峰 h。
    models2.EventRNN 23:14 的 ★ 修正证实了这点：若 hidden 只给 f×H 个非零单元，
    末步读出层拿到的是近乎全零的向量，整轮训练停在机会线。这里不额外花成本
    （u 本来就有），只是别把稀疏化用在读出上——稀疏化节省的是循环计算。
    """
    fam = "event"

    def __init__(self, n_in, H, lam=0.8, G=8, f_block=0.25, tau=0.1):
        super().__init__()
        assert H % G == 0, "H 必须能被 G 整除（H=%d, G=%d）" % (H, G)
        self.H, self.G, self.s = H, G, H // G
        self.lam, self.tau = lam, tau
        self.f_block = f_block
        self.W_in = nn.Linear(n_in, H)
        # 注意存储方向：W_src[i, j] = 源单元 i -> 目的单元 j。
        # 这样"只取活跃源单元的行"是 index_select(0, idx) = 连续行拷贝（~15us/步，H=512,k=128）；
        # 若按 [目的, 源] 存，"取源列"是跨步 strided 拷贝（实测 ~130us/步），稀疏乘会比稠密还慢。
        self.W_src = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        # 块 -> 单元号映射，(G, s)；直接用 top 块索引生成 gather 索引，省掉 compare+nonzero
        self.register_buffer("blk_units", torch.arange(H).view(G, self.s))
        self._init_stats(H)

    def recurrent_params(self):
        return self.H * self.H

    def forward(self, x):
        B, T, _ = x.shape
        s = self.s
        Kg = max(1, int(round(self.f_block * self.G)))
        u = torch.zeros(B, self.H, device=x.device)
        h = torch.zeros(B, self.H, device=x.device)
        # 同上：t=0 的 h≡0，空索引跳过第一次 gather 乘
        idx = torch.zeros(0, dtype=torch.long, device=x.device)
        out = []
        for t in range(T):
            u = self.lam * u + self.W_in(x[:, t])
            if idx.numel() > 0:
                # 只由活跃块（=活跃源单元）贡献；行 gather 连续、GEMM 形状 (B,k)@(k,H) 干净
                u = u + h.index_select(1, idx) @ self.W_src.index_select(0, idx)
            # 块 saliency = 块内 |u| 的 batch 平均 → 选 top-Kg 块（全 batch 共用一份 mask）
            a = u.abs()                                               # 复用：下一行 STE 也要
            sal = a.view(B, self.G, s).mean(dim=2).mean(dim=0)         # (G,)
            top = sal.topk(Kg).indices
            hard_b = torch.zeros(self.G, device=x.device).scatter_(0, top, 1.0)
            hard = hard_b.repeat_interleave(s)                        # (H,)
            soft = torch.sigmoid(a / self.tau)
            m = soft - soft.detach() + hard
            h = u * m                                                 # 稀疏尖峰：下一步递推的输入
            out.append(u)                                             # 隐藏 = 稠密膜电位（供读出）
            u = u * (1.0 - hard)
            idx = self.blk_units.index_select(0, top).flatten()        # 活跃单元（按块展开）
            if self.training:
                self._nnz.append(int(idx.numel()))
                self._pair.append(Kg / float(self.G))
        self._flush_stats()
        return out

    def extra(self):
        d = super().extra()
        d["G"] = self.G
        d["K_blocks"] = max(1, int(round(self.f_block * self.G)))
        return d


ARCHS = {"hybrid": HybridRNN, "block": BlockEventRNN}


def build(name, n_in, H, **kw):
    """'hybrid' / 'hybrid@0.002' / 'block@8' / 'block@8f0.125'。"""
    base, _, spec = name.partition("@")
    if base == "hybrid":
        if spec:
            kw["f_target"] = float(spec)
        return HybridRNN(n_in, H, **kw), HybridRNN.fam
    if base == "block":
        if spec:
            g, _, fb = spec.partition("f")
            kw["G"] = int(g)
            if fb:
                kw["f_block"] = float(fb)
        return BlockEventRNN(n_in, H, **kw), BlockEventRNN.fam
    raise KeyError("models3 不认识架构 %r（可选 %s）" % (name, list(ARCHS)))


def _selftest():
    torch.manual_seed(0)
    n_in, H, B, T = 25, 256, 8, 11
    x = torch.zeros(B, T, n_in)
    x[:, :, 3] = 1.0
    for name in ("hybrid", "hybrid@0.002", "block@4", "block@8", "block@16"):
        m, fam = build(name, n_in, H)
        outs = m(x)
        assert len(outs) == T and outs[0].shape == (B, H), (name, len(outs))
        p = sum(q.numel() for q in m.parameters())
        rp = m.recurrent_params()
        ex = m.extra()
        # hidden 全部是稠密的 (B,H)（读出层要看全部单元）；稀疏的是"门控"，
        # 用 union_frac 表示（= 参与递推计算的单元比例）。
        print("[%-14s] fam=%-6s params=%6d  recurrent=%6d (dense=%6d)  "
              "hidden=%s  gate_union=%.3f  pair=%.4f"
              % (name, fam, p, rp, H * H, tuple(outs[-1].shape),
                 ex["union_frac"], ex["pair_rate"]))
    # 反向必须能走通（STE）：注意损失要用 hidden，不能用 mask
    m, _ = build("hybrid", n_in, H)
    torch.stack(m(x), 0).pow(2).sum().backward()
    g = [q.grad is not None and torch.isfinite(q.grad).all() for q in m.parameters()]
    print("[grad] hybrid 全部参数拿到有限梯度:", all(g))
    m, _ = build("block@8", n_in, H)
    torch.stack(m(x), 0).pow(2).sum().backward()
    print("[grad] block@8 全部参数拿到有限梯度:",
          all(q.grad is not None and torch.isfinite(q.grad).all() for q in m.parameters()))
    print("MODELS3_SELFTEST_OK")


if __name__ == "__main__":
    _selftest()
