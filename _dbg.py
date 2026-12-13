import torch, numpy as np, models2, tasks2
torch.set_num_threads(2)
t = tasks2.get("mqar4")
torch.manual_seed(0)
m = models2.EventBalRNN(t.n_in, 64, f_target=0.02, learnable_bias=False)
m.train()
x, _ = t.make_batch(8, np.random.default_rng(0))
for _ in range(5):
    m(x)
print("ever sum:", int(m.ever.sum()), "of", m.ever.numel())
print("extra:", m.extra())
# 直接看 forward 里那行有没有被执行
import inspect, io
src = io.open("models2.py", encoding="utf-8").read()
i = src.find("self.ever |= hot")
print("source line:", repr(src[i-120:i+40]))
