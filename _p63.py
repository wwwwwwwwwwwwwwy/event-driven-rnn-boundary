import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
if "class EventGRNN" in s: print("already"); raise SystemExit
add = '''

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
            idx = hot.nonzero(as_tuple=False).flatten()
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

'''
s = s.replace("def count_params(model, n_in, H, n_classes):", add + "def count_params(model, n_in, H, n_classes):")
s = s.replace('''    if name.startswith("eventq"):''',
'''    if name.startswith("eventg"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventGRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("eventq"):''')
io.open(p,"w",encoding="utf-8").write(s)
print("EventGRNN added")
