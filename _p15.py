import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
if "class EventFastRNN" in s:
    print("already"); raise SystemExit
add = '''

class EventFastRNN(nn.Module):
    """事件驱动快版：反馈控制器调阈值（无排序）+ torch.where 选分支（无 STE）。

    三点优化（依据分段计时：top-K 占理论下限 65%，sigmoid 软掩码纯属多余）：
      1. 阈值用比例控制器逼近目标放电率：thr += eta*(实际率 - f_target)。O(BH) 比较，无排序。
      2. 不需要 STE：h = where(mask, tanh(u), h*decay)，梯度自然从被选中的分支流回。
      3. 循环写入仍只碰活跃列（并集），这是算力节省的来源。
    """
    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, eta=0.02):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target, self.eta = f_target, eta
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


'''
s = s.replace("def count_params(model, n_in, H, n_classes):", add + "def count_params(model, n_in, H, n_classes):")
s = s.replace('''    if name.startswith("event"):
        f = float(name.split("@")[1]) if "@" in name else 0.05
        return EventRNN(n_in, H, f_target=f, **kw), "event"''',
'''    if name.startswith("eventf"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventFastRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("event"):
        f = float(name.split("@")[1]) if "@" in name else 0.05
        return EventRNN(n_in, H, f_target=f, **kw), "event"''')
io.open(p,"w",encoding="utf-8").write(s)
print("EventFastRNN added")
