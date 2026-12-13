import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()

# (a) 重写 §5c 整段
i = s.find('    L += ["### 5c. 抗坍缩（负载均衡）的比较：未能干净归因", "",')
j = s.find('    # ---- 5d λ 扫描')
assert 0 <= i < j
new5c = '''    L += ["### 5c. 负载均衡损失：在正确实现上没有净收益", "",
          "早期试过三个版本，都因实现缺陷不可归因（缺 STE、bias 与主干同 lr、λ 扫描），",
          "那批数据隔离在 `results/pareto_buggy_eventb.json`。", "",
          "在 §1c 的正确实现上（STE + 阈值带梯度），同一脚本跑 λ=0 与 λ=1：", "",
          "| 臂 | acc | 并集 | n |", "|---|---|---|---|",
          "| λ=0（无均衡损失） | 0.280 ± 0.024 | 9.6% | 3 |",
          "| λ=1（有均衡损失） | 0.294 ± 0.020 | 9.6% | 3 |", "",
          "差值 **+0.014**，小于一个标准差（n=3），并集完全相同。",
          "所以：**没有观察到收益，也没有观察到代价。** 样本量不足以判定「有效」。", "",
          "这条对照的价值在于它把早期「负载均衡把精度搞崩了」的读法彻底排除：",
          "在正确实现上，λ 从 0 到 1 只动了 0.014。", ""]

'''
s = s[:i] + new5c + s[j:]

# (b) §5d 结尾措辞
old_b = '''"**本文因此不把「负载均衡无效」当作结论**——它从未在正确实现上被检验。"'''
new_b = '''"这段是**旧实现**上的历史记录，只用来回答「崩溃是不是均衡损失造成的」；",
              "正确实现上的 λ=0 / λ=1 对照见 §5c。"'''
assert old_b in s
s = s.replace(old_b, new_b, 1)

# (c) 交叉引用 §5a -> §5c
old_c = '"§5a 里「自适应阈值能分配放电」的猜测据此撤回。"'
new_c = '"「逐神经元可学阈值能重新分配放电」这个猜测据此撤回。"'
assert old_c in s
s = s.replace(old_c, new_c, 1)

io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("5c rewritten with the real lambda comparison; cross-refs fixed")
