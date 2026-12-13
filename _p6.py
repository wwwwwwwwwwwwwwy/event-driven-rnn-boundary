import io
p="esu.py"; s=io.open(p,encoding="utf-8").read()
old = """            union = hard.sum(0) > 0
            self._last_idx = union.nonzero(as_tuple=False).flatten()
            nnz.append(int(union.sum()))
            outs.append(h)
        self.last_nnz = int(sum(nnz) / max(1, len(nnz)))
        self.last_frac = self.last_nnz / self.H"""
new = """            union = hard.sum(0) > 0
            self._last_idx = union.nonzero(as_tuple=False).flatten()
            if self.training:
                # 只在训练前向里统计，避免被 eval 的大 batch 覆盖
                nnz.append(int(union.sum()))
                self._pair.append(float(hard.mean()))
            outs.append(h)
        if nnz:
            self.last_nnz = int(sum(nnz) / len(nnz))
            self.last_frac = self.last_nnz / self.H          # batch 并集比例 = 真实计算量
        if self._pair:
            self.last_pair = float(sum(self._pair) / len(self._pair))   # 每(样本,单元)放电率
        self._pair = []"""
assert old in s
s = s.replace(old, new)
s = s.replace("""        self.last_nnz = 0
        self.last_frac = 0.0""",
"""        self.last_nnz = 0
        self.last_frac = 0.0
        self.last_pair = 1.0
        self._pair = []""")
io.open(p,"w",encoding="utf-8").write(s)
print("split pair-rate vs union")
