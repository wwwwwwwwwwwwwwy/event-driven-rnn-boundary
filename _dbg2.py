import torch
b = torch.zeros(4, dtype=torch.bool)
b |= torch.tensor([True, False, True, False])
print("plain bool tensor |= :", b.tolist())

import torch.nn as nn
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("ever", torch.zeros(4, dtype=torch.bool), persistent=False)
    def forward(self):
        hot = torch.tensor([True, False, True, False])
        self.ever |= hot
        return hot
m = M()
print("before:", m.ever.tolist(), "id", id(m.ever))
m()
print("after :", m.ever.tolist(), "id", id(m.ever), "buffer id", id(m._buffers["ever"]))
