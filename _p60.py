import io
p="models2.py"; s=io.open(p,encoding="utf-8").read()
old = '''    @staticmethod
    def backward(ctx, g):
        hk, Wk = ctx.saved_tensors
        grad_hk = g @ Wk.t()                    # (B,H)@(H,k) -> (B,k)
        grad_Wk = g.t() @ hk                    # (k,H)
        return grad_hk, grad_Wk, None, None'''
new = '''    @staticmethod
    def backward(ctx, g):
        hk, Wk = ctx.saved_tensors              # hk (B,k), Wk (k,H)
        grad_hk = g @ Wk.t()                    # (B,H)@(H,k) -> (B,k)
        grad_Wk = hk.t() @ g                    # (k,B)@(B,H) -> (k,H)
        return grad_hk, grad_Wk, None, None'''
assert old in s
s = s.replace(old, new)
s = s.replace('        u = u + _SparseMM.apply(h[:, idx], Wk, idx, self.H)',
              '        u = u + _SparseMM.apply(h[:, idx], Wk.t(), idx, self.H)')
io.open(p,"w",encoding="utf-8").write(s)
print("forward/backward shapes aligned")
