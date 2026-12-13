import io
p="micro_scatter.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace("b_idx = torch.arange(B, generator=g).repeat_interleave(n_per)",
              "b_idx = torch.arange(B).repeat_interleave(n_per)")
s = s.replace("j_idx = torch.cat([torch.randperm(H, generator=g)[:n_per] for _ in range(B)])",
              "j_idx = torch.cat([torch.randperm(H, generator=g)[:n_per] for _ in range(B)])")
io.open(p,"w",encoding="utf-8").write(s)
print("fixed arange")
