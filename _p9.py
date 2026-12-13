import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
old = """            if self.training:
                with torch.no_grad():
                    k = max(1, int(round((1.0 - self.f_target) * B)))
                    self.theta_i = u.abs().kthvalue(k, dim=0).values.detach()
            hard = (u.abs() > self.theta_i).float()"""
new = """            # 全局 top-K：在整个 (B,H) 上取 K = f * B * H 个最大膜电位。
            # 好处：放电率精确可控，不受 batch 离散化限制（分位数法只能取 1/B 的倍数）。
            K = max(1, int(round(self.f_target * B * self.H)))
            scores = u.abs().flatten()
            thr = scores.kthvalue(scores.numel() - K + 1).values
            hard = (u.abs() >= thr).float()"""
assert old in s
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)
print("global top-K installed")
