import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
old = '''            score = u.abs() + self.bias          # 偏置参与选择
            if self.training:
                with torch.no_grad():
                    K = max(1, int(round(self.f_target * B * self.H)))
                    flat = score.detach().flatten()
                    self.thr = flat.kthvalue(flat.numel() - K + 1).values.detach()
            hot = score.amax(0) >= self.thr
            idx = hot.nonzero(as_tuple=False).flatten()
            mask = score >= self.thr
            # STE：与 EventRNN 一致的替代梯度。去掉它精度会从 0.16 掉到 0.06（实测）。
            soft = torch.sigmoid((score - self.thr) / 0.1)
            m = soft - soft.detach() + mask.to(soft.dtype)'''
new = '''            score = u.abs() + self.bias          # 偏置参与选择
            # ★ 必须与 EventRNN 完全一致：每步都算、且不 detach。
            #   thr 依赖 u（第 K 阶统计量），这个梯度路径是基线 STE 的一部分；
            #   detach 掉会让 acc 从 0.160 掉到 0.059（已实测）。
            K = max(1, int(round(self.f_target * B * self.H)))
            flat = score.flatten()
            thr = flat.kthvalue(flat.numel() - K + 1).values
            mask = (score >= thr).float()
            hot = mask.amax(0) > 0
            idx = hot.nonzero(as_tuple=False).flatten()
            soft = torch.sigmoid((score - thr) / 0.1)
            m = soft - soft.detach() + mask'''
assert old in s
s = s.replace(old, new)
s = s.replace('''                soft_rate = torch.sigmoid((score - self.thr) / 0.1).mean(0)   # (H,)''',
              '''                soft_rate = torch.sigmoid((score - thr) / 0.1).mean(0)   # (H,)''')
io.open(p,"w",encoding="utf-8").write(s)
print("thr now computed like EventRNN (per-step, not detached)")
