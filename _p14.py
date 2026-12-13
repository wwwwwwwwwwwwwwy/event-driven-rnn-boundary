import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()

s = s.replace("""    def __init__(self, n_in, H, lam=0.8, f_target=0.05, tau=0.1):
        super().__init__()
        self.H, self.lam = H, lam""",
"""    def __init__(self, n_in, H, lam=0.8, f_target=0.05, tau=0.1, decay=0.9):
        super().__init__()
        self.H, self.lam, self.decay = H, lam, decay""")

old = """            hard = (u.abs() >= thr).float()
            soft = torch.sigmoid((u.abs() - self.theta_i) / self.tau)
            m = soft - soft.detach() + hard
            h = u * m
            u = u * (1.0 - hard)"""
new = """            hard = (u.abs() >= thr).float()
            soft = torch.sigmoid((u.abs() - thr) / self.tau)
            m = soft - soft.detach() + hard
            # ★ 修正：h 是持久广播状态（未发放按 decay 保持），发放单元取新值。
            #   旧写法 h = u*m 让读出层在末步只看到 f×H 个非零单元（f=0.2% 时只剩 1 个）→ 全部停在机会线。
            h = h * self.decay * (1.0 - m) + m * torch.tanh(u)
            u = u * (1.0 - hard)"""
assert old in s, "anchor not found"
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)
print("patched: persistent broadcast state + decay")
