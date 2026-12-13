import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
if "class EventOptRNN" in s:
    print("already"); raise SystemExit
add = '''

class EventOptRNN(nn.Module):
    """mask-aware 优化版：摊销阈值 + amax 取索引 + 复用 |u|。

    优化点（依据实测：gather 本身比稠密快 2.4x，所以瓶颈在别处）：
      1. 阈值每 R 步算一次（摊销 top-K），中间复用；
      2. 用 |u|.amax(0) >= thr 直接得到活跃单元，避免构造 (B,H) 布尔掩码再 any/nonzero；
      3. |u| 只算一次，掩码与 where 复用同一个张量。
    """
    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9, refresh=10):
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
            idx = hot.nonzero(as_tuple=False).flatten()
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

'''
s = s.replace("def count_params(model, n_in, H, n_classes):", add + "def count_params(model, n_in, H, n_classes):")
s = s.replace('''    if name.startswith("eventx"):''',
'''    if name.startswith("evento"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventOptRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("eventx"):''')
io.open(p,"w",encoding="utf-8").write(s)
print("EventOptRNN added")
