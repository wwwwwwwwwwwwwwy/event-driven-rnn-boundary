import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace('        return hk @ Wk.t()                     # (B,k) @ (k,H) -> (B,H)',
              '        return hk @ Wk                         # (B,k) @ (k,H) -> (B,H)')
s = s.replace('        grad_hk = g @ Wk                        # (B,k)',
              '        grad_hk = g @ Wk.t()                    # (B,H)@(H,k) -> (B,k)')
s = s.replace('        u = u + _SparseMM.apply(h[:, idx], Wk.t(), idx, self.H)',
              '        u = u + _SparseMM.apply(h[:, idx], Wk.t().t().contiguous() if False else Wk, idx, self.H)')
# 上面写复杂了，直接传 Wk (H,k)
s = s.replace('        u = u + _SparseMM.apply(h[:, idx], Wk.t().t().contiguous() if False else Wk, idx, self.H)',
              '        u = u + _SparseMM.apply(h[:, idx], Wk, idx, self.H)')
io.open(p,"w",encoding="utf-8").write(s)
print("shapes fixed")
