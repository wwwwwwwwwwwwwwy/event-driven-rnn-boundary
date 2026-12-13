import io
p="esu.py"; s=io.open(p,encoding="utf-8").read()

# 1) EventRNN 增加稳态阈值
s = s.replace(
"""    def __init__(self, n_in, n_classes, H=256, lam=0.8, theta=0.5, tau=0.1):
        super().__init__()
        self.H, self.lam = H, lam
        self.theta, self.tau = theta, tau""",
"""    def __init__(self, n_in, n_classes, H=256, lam=0.8, theta=0.5, tau=0.1,
                 f_target=0.08, eta_theta=0.02):
        super().__init__()
        self.H, self.lam = H, lam
        self.theta, self.tau = theta, tau
        # 稳态内在可塑性：每个神经元自己调阈值，把放电率拉向 f_target。
        # 对应生物学里的 intrinsic plasticity / synaptic scaling，同时把稀疏度控制在有算力收益的区间。
        self.f_target, self.eta_theta = f_target, eta_theta
        self.register_buffer("theta_i", torch.full((H,), float(theta)))
        self.register_buffer("f_run", torch.full((H,), float(f_target)))""")

# 2) forward 用 theta_i 并在 no_grad 下更新
s = s.replace(
"""            hard = (u.abs() > self.theta).float()""",
"""            hard = (u.abs() > self.theta_i).float()""")
s = s.replace(
"""            soft = torch.sigmoid((u.abs() - self.theta) / self.tau)""",
"""            soft = torch.sigmoid((u.abs() - self.theta_i) / self.tau)""")
s = s.replace(
"""            union = hard.sum(0) > 0""",
"""            if self.training:
                with torch.no_grad():
                    f = hard.mean(0)
                    self.f_run.mul_(0.99).add_(0.01 * f)
                    self.theta_i.add_(self.eta_theta * (self.f_run - self.f_target))
                    self.theta_i.clamp_(0.05, 20.0)
            union = hard.sum(0) > 0""")
io.open(p,"w",encoding="utf-8").write(s)
print("patched: homeostatic thresholds")
