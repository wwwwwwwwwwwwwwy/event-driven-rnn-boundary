import io
p = "README.md"; s = io.open(p, encoding="utf-8").read()
if "### 2b." in s:
    print("already"); raise SystemExit
anchor = "### 3. 两条路线的失败模式（一条已撤回）"
assert anchor in s
new = """### 2b. 样本效率：可用配置上的 acc-vs-并集

坍缩臂的曲线没有代表性（那条配置本来就训不起来）。下面是**能训练起来的那条实现**
（STE + 阈值参与梯度、bias 冻结、H=1024、900 步、3 seeds、同一脚本）：

| 每对放电率 f | acc | 并集 | 相对 f=0.2% |
|---|---|---|---|
| 0.2% | 0.288 ± 0.018 | 9.87% | 1.00× |
| 0.5% | 0.301 ± 0.029 | 20.45% | 2.07× |
| 1.0% | 0.306 ± 0.018 | 34.08% | 3.45× |
| 稠密（对照） | 0.312 | 100% | 10.1× |

**并集涨 3.45 倍，精度只涨 0.018。** 也就是说在这个任务上，
「多放电」几乎换不到精度，只换到计算量——和坍缩臂上看到的趋势一致，
但这次是在**能学会的配置**上，不是坏掉的配置。

"""
s = s.replace(anchor, new + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("README 2b added")
