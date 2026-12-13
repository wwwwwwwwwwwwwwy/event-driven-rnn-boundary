import io
p = "models2.py"; s = io.open(p, encoding="utf-8").read()

# --- __init__ 增加三个开关（默认值 = 现有行为，不影响任何已记录数字） ---
old_init = '''    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target = f_target
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.bias = nn.Parameter(torch.zeros(H))       # 可学习阈值偏置'''
new_init = '''    def __init__(self, n_in, H, lam=0.8, f_target=0.002, decay=0.9,
                 use_ste=True, detach_thr=False, learnable_bias=True):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay
        self.f_target = f_target
        self.use_ste, self.detach_thr = use_ste, detach_thr
        self.W_in = nn.Linear(n_in, H)
        self.W = nn.Parameter(torch.randn(H, H) * (1.2 / math.sqrt(H)))
        self.bias = nn.Parameter(torch.zeros(H))       # 可学习阈值偏置
        if not learnable_bias:
            self.bias.requires_grad_(False)'''
assert old_init in s
s = s.replace(old_init, new_init, 1)

# --- forward：thr 的 detach 与 STE 变成开关 ---
old = '''            K = max(1, int(round(self.f_target * B * self.H)))
            flat = score.flatten()
            thr = flat.kthvalue(flat.numel() - K + 1).values
            mask = (score >= thr).float()
            hot = mask.amax(0) > 0
            idx = hot.nonzero(as_tuple=False).flatten()
            soft = torch.sigmoid((score - thr) / 0.1)
            m = soft - soft.detach() + mask'''
new = '''            K = max(1, int(round(self.f_target * B * self.H)))
            flat = score.flatten()
            thr = flat.kthvalue(flat.numel() - K + 1).values
            if self.detach_thr:
                thr = thr.detach()
            mask = (score >= thr).float()
            hot = mask.amax(0) > 0
            idx = hot.nonzero(as_tuple=False).flatten()
            if self.use_ste:
                soft = torch.sigmoid((score - thr) / 0.1)
                m = soft - soft.detach() + mask
            else:
                m = mask'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("EventBalRNN: use_ste / detach_thr / learnable_bias flags added (defaults preserve behaviour)")
