"""等价性测试：eventx 与 eventb(λ=0) 在同一份权重下应产生相同的 h 序列。"""
import torch, numpy as np, models2, tasks2
torch.set_num_threads(2)
task = tasks2.get("mqar4")
torch.manual_seed(0)
A = models2.EventRNN(task.n_in, 128, f_target=0.002)
B = models2.EventBalRNN(task.n_in, 128, f_target=0.002)
with torch.no_grad():
    B.W.copy_(A.W); B.W_in.weight.copy_(A.W_in.weight); B.W_in.bias.copy_(A.W_in.bias)
    B.bias.zero_()
A.train(); B.train()
x,_ = task.make_batch(64, np.random.default_rng(0))
with torch.no_grad():
    ha = A(x); hb = B(x)
    d = max(float((a-b).abs().max()) for a,b in zip(ha,hb))
print("最大逐元素差 %.3e" % d)
print("A 并集 %.4f  B 并集 %.4f" % (A.last_frac, B.last_frac))
print("A 每对 %.5f  B 每对 %.5f" % (A.last_pair, B.last_pair))
if d > 1e-5:
    print("→ 两者不等价，需要逐项排查")
else:
    print("→ 等价（在数值误差内）")
