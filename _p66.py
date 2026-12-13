import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
if "class EventBalRNN" in s: print("already"); raise SystemExit
add = '''

class EventBalRNN(nn.Module):
    """抗坍缩版：可学习阈值偏置 + 负载均衡损失。

    坍缩的机制是「少数单元被反复选中」。两处针对性修改：
      1. 每个单元一个可学习阈值偏置 b_i，让不同单元的发放难度可以分化；
      2. 负载均衡项：惩罚各单元实际放电率偏离均值（等价于让放电在单元间摊平）。
    注意：均衡会让「并集」上升（更多不同单元参与），所以这会牺牲墙钟——这是 §8 的预判。
    """
    fam = "event"

    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target = f_target
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.bias = nn.Parameter(torch.zeros(H))       # 可学习阈值偏置
        self.register_buffer("thr", torch.tensor(0.5))
        self.last_frac, self.last_pair = 1.0, 1.0
        self.last_bal = 0.0
        self._u, self._p, self._bal = [], [], []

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
            if self.training:
                with torch.no_grad():
                    K = max(1, int(round(self.f_target * B * self.H)))
                    flat = score.detach().flatten()
                    self.thr = flat.kthvalue(flat.numel() - K + 1).values.detach()
            hot = score.amax(0) >= self.thr
            idx = hot.nonzero(as_tuple=False).flatten()
            mask = score >= self.thr
            h = torch.where(mask, torch.tanh(u), h * self.decay)
            u = torch.where(mask, torch.zeros_like(u), u)
            if self.training:
                rate = mask.float().mean(0)                 # (H,) 每单元放电率
                self._bal.append(float(((rate - rate.mean()) ** 2).mean()))
                self._p.append(float(mask.float().mean()))
                self._u.append(int(idx.numel()))
            out.append(h)
        if self._u:
            self.last_frac = float(sum(self._u) / len(self._u)) / self.H
            self.last_pair = float(sum(self._p) / len(self._p))
            self.last_bal = float(sum(self._bal) / len(self._bal))
        self._u, self._p, self._bal = [], [], []
        return out

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "balance": round(self.last_bal, 6)}

'''
s = s.replace("def count_params(model, n_in, H, n_classes):", add + "def count_params(model, n_in, H, n_classes):")
s = s.replace('''    if name.startswith("eventg"):''',
'''    if name.startswith("eventb"):
        f = float(name.split("@")[1]) if "@" in name else 0.002
        return EventBalRNN(n_in, H, f_target=f, **kw), "event"
    if name.startswith("eventg"):''')
io.open(p,"w",encoding="utf-8").write(s)
print("EventBalRNN added")
