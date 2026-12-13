import io, inspect, torch, numpy as np, models2, tasks2
torch.set_num_threads(2)
src = io.open("models2.py", encoding="utf-8").read()
print("class EventBalRNN 出现次数:", src.count("class EventBalRNN"))
t = tasks2.get("mqar4")
torch.manual_seed(0)
m = models2.EventBalRNN(t.n_in, 64, f_target=0.02, learnable_bias=False)
print("class:", type(m).__module__ + "." + type(m).__name__)
print("buffers:", list(m._buffers.keys()))
s = inspect.getsource(type(m).forward)
print("forward 含 ever 行:", "self.ever |= hot" in s)
x, _ = t.make_batch(8, np.random.default_rng(0))
m.train(); m(x)
print("after 1 fwd: ever.sum =", int(m.ever.sum()), "| union", m.last_frac)
# 直接重算一次 hot 看看
u = torch.zeros(8, 64); 
print("高位 dtype:", m.ever.dtype, m.ever.shape)
