import io
p = "models2.py"; s = io.open(p, encoding="utf-8").read()

old = '''        self.soft_rate = None
        self._u, self._p, self._bal = [], [], []'''
new = '''        self.soft_rate = None
        self._u, self._p, self._bal = [], [], []
        # 坍缩的硬指标：整个训练里到底有多少个不同单元发过火。
        self.register_buffer("ever", torch.zeros(H, dtype=torch.bool), persistent=False)'''
assert old in s
s = s.replace(old, new, 1)

old2 = '''                self._u.append(int(idx.numel()))
            out.append(h)'''
new2 = '''                self._u.append(int(idx.numel()))
            self.ever |= hot
            out.append(h)'''
assert old2 in s
s = s.replace(old2, new2, 1)

old3 = '''    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "balance": round(self.last_bal, 6)}'''
new3 = '''    def reset_ever(self):
        self.ever.zero_()

    def extra(self):
        return {"union_frac": round(self.last_frac, 4),
                "pair_rate": round(self.last_pair, 5),
                "balance": round(self.last_bal, 6),
                "distinct_frac": round(float(self.ever.float().mean()), 4)}'''
assert old3 in s
s = s.replace(old3, new3, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("distinct-neuron counter added to EventBalRNN (additive)")
