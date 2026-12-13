import io
p="runner.py"; s=io.open(p,encoding="utf-8").read()
# 按估计代价排序：steps * H^2，贵的不许挡在前面
s = s.replace('''    uniq.sort(key=lambda j: (j["prio"], j["H"], j["task"], j["arch"]))
    return uniq''',
'''    def est_cost(j):
        # 粗略代价：步数 × H² （循环 matmul 主导）；attn 额外乘 T
        base = STEPS[j["task"]] * (j["H"] ** 2)
        tlen = {"mqar4": 11, "mqar8": 19, "copy8": 17, "copy16": 33, "dmts": 16}[j["task"]]
        if j["arch"] == "attn":
            base *= (tlen / 11.0)
        if j["arch"].startswith("event"):
            base *= 0.3          # 稀疏更新理论上更便宜
        return base

    uniq.sort(key=lambda j: (j["prio"], est_cost(j)))
    return uniq''')
io.open(p,"w",encoding="utf-8").write(s)
print("sorted by estimated cost")
