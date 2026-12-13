"""梯度等价性：同一权重、同一输入，比较两者对 W 的梯度。"""
import torch, numpy as np, models2, tasks2
torch.set_num_threads(2)
task = tasks2.get("mqar4")
torch.manual_seed(0)
A = models2.EventRNN(task.n_in, 128, f_target=0.002)
B = models2.EventBalRNN(task.n_in, 128, f_target=0.002)
with torch.no_grad():
    B.W.copy_(A.W); B.W_in.weight.copy_(A.W_in.weight); B.W_in.bias.copy_(A.W_in.bias)
    B.bias.zero_()
lossf = torch.nn.CrossEntropyLoss()
x,y = task.make_batch(64, np.random.default_rng(0))

def grads(m):
    m.zero_grad()
    h = m(x)
    lg = h[-1] @ torch.ones(h[-1].shape[1], 2, requires_grad=False).to(h[-1].dtype)
    # 简单代理损失：对最后一步的 L1 范数，避免引入 head
    loss = h[-1].abs().mean()
    loss.backward()
    return m.W.grad.clone()

ga, gb = grads(A), grads(B)
d = float((ga-gb).abs().max())
rel = d / (float(ga.abs().max()) + 1e-12)
print("W 梯度最大绝对差 %.6e   相对 %.3e" % (d, rel))
print("A 梯度范数 %.6f   B 梯度范数 %.6f" % (float(ga.norm()), float(gb.norm())))
if rel > 1e-4:
    print("→ 梯度不等价")
    # 差异集中在哪
    i = int((ga-gb).abs().argmax())
    print("  最大差位置 %d: A=%.6f B=%.6f" % (i, float(ga.flatten()[i]), float(gb.flatten()[i])))
else:
    print("→ 梯度等价（数值误差内）")
