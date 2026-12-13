import io
p="esu.py"; s=io.open(p,encoding="utf-8").read()

old = """            hard = (u.abs() > self.theta_i).float()"""
new = """            # 精确分位数阈值：θ_i = |u_i| 在 batch 上的 (1-f) 分位数。
            # 一步到位，不依赖慢速积分控制器；保证每样本放电率≈f_target。
            if self.training and self.f_target < 1.0:
                with torch.no_grad():
                    k = max(1, int(round((1.0 - self.f_target) * u.shape[0])))
                    self.theta_i = u.abs().kthvalue(k, dim=0).values.detach()
            hard = (u.abs() > self.theta_i).float()"""
assert old in s
s = s.replace(old, new)

# 去掉原来的慢速控制器，只保留运行平均用于报告
old2 = """            if self.training:
                with torch.no_grad():
                    f = hard.mean(0)
                    self.f_run.mul_(0.99).add_(0.01 * f)
                    self.theta_i.add_(self.eta_theta * (self.f_run - self.f_target))
                    self.theta_i.clamp_(0.05, 20.0)
"""
new2 = """            if self.training:
                with torch.no_grad():
                    self.f_run.mul_(0.99).add_(0.01 * hard.mean(0))
"""
assert old2 in s
s = s.replace(old2, new2)
io.open(p,"w",encoding="utf-8").write(s)
print("quantile threshold installed")
