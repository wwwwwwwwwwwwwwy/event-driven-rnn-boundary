import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
if "class EventQRNN" in s: print("already"); raise SystemExit
add = '''

class _SparseMM(torch.autograd.Function):
    """mask-aware 自定义反向：只对活跃列算 grad_W，再 scatter 回去。

    通用 index_select 的反向会把梯度摊成完整的 H×H；这里显式只算 k 列。
    """
    @staticmethod
    def forward(ctx, hk, Wk, idx, H):
        ctx.save_for_backward(hk, Wk)
        ctx.idx = idx
        ctx.H = H
        return hk @ Wk.t()                     # (B,k) @ (k,H) -> (B,H)

    @staticmethod
    def backward(ctx, g):
        hk, Wk = ctx.saved_tensors
        grad_hk = g @ Wk                        # (B,k)
        grad_Wk = g.t() @ hk                    # (k,H)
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
            idx = hot.nonzero(as_tuple=False).flatten()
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

'''
s = s.replace("def count_params(model, n_in, H, n_classes):", add + "def count_params(model, n_in, H, n_classes):")
s = s.replace('''    if name.startswith("evento"):''',
'''    if name.startswith("eventq"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventQRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("evento"):''')
io.open(p,"w",encoding="utf-8").write(s)
print("EventQRNN added")
