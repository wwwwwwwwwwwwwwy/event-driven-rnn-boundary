import io
p = "README.md"; s = io.open(p, encoding="utf-8").read()
old = """**但 H=4096 只有墙钟结论，没有精度结论**：那次跑 dense 仍用为 H=1024 调的 lr=1e-4，根本没学会
（acc 0.059 ≈ 随机基线 0.0625），所以「更快且同样准」这句话在 H=4096 不能说。"""
new = """**但 H=4096 只有墙钟结论，没有精度结论**：稠密在该宽度上试了四个 lr（1e-4 / 3e-4 / 5e-4 / 1e-3），
全部停在机会线（acc 0.059 / 0.043 / 0.043 / 0.0625，随机基线 0.0625）；而同一协议下
H=2048 的稠密能到 **0.301**。所以失败是 H=4096 特有，且「更快且同样准」这句话在 H=4096 不能说。"""
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("README H=4096 paragraph synced")
