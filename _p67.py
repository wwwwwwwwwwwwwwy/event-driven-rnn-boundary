import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
old = '''            if self.training:
                rate = mask.float().mean(0)                 # (H,) 每单元放电率
                self._bal.append(float(((rate - rate.mean()) ** 2).mean()))'''
new = '''            if self.training:
                # 可微软放电率：硬掩码对 bias 不可导，均衡损失必须走 soft 路径
                soft_rate = torch.sigmoid((score - self.thr) / 0.1).mean(0)   # (H,)
                self.soft_rate = soft_rate
                bal_t = ((soft_rate - soft_rate.mean()) ** 2).mean()
                self._bal.append(float(bal_t.detach()))'''
assert old in s
s = s.replace(old, new)
s = s.replace('''        self.last_bal = 0.0''', '''        self.last_bal = 0.0
        self.soft_rate = None''')
io.open(p,"w",encoding="utf-8").write(s)
print("soft rate added (differentiable)")
