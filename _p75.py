import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
if "### 1b." in s: print("already"); raise SystemExit
anchor = '''    # ---- 2 并集'''
sec = '''    # ---- 1b STE 是必需的
    L += ["### 1b. 替代梯度（STE）是这条机制的必要条件，不是优化技巧", "",
          "一个看似更干净的写法是把门控写成 `torch.where(mask, tanh(u), h*decay)`——",
          "前向完全一样，但梯度只流向被选中的分支。实测代价：", "",
          "| 写法 | acc（f=0.002, H=1024, 900 步） |", "|---|---|",
          "| 硬掩码 + **STE**（`m = soft - soft.detach() + hard`） | **0.160** |",
          "| 硬掩码 + `torch.where`（无 STE） | 0.059 |", "",
          "**差 2.7 倍。** 原因是 STE 让「接近阈值但未发放」的单元也拿到梯度，",
          "否则未被选中的单元永远学不到东西——在 0.2% 的放电率下，这意味着绝大多数单元是死的。", "",
          "这条对任何复现这条机制的人是必要的提醒：**稀疏门控本身不可微，必须配替代梯度**。", ""]

'''
s = s.replace(anchor, sec + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("1b added")
