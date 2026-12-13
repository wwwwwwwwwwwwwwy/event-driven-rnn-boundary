import io
p = "README.md"; s = io.open(p, encoding="utf-8").read()
old = "**并集从 2.2% 提到 8.66% 反而更慢（0.816 → 0.719）**——稠密在同一宽度下两个轴都占优：\n精度 0.312 vs 0.280，墙钟 1.00× vs 0.719×。\n两行来自两次独立 ABBA，各自 dense 基线不同（62.41 vs 59.09），**只比较行内比值**。"
new = ("**并集从 2.2%（`pareto_acc_union.json`）提到 8.66% 反而更慢（0.816 → 0.719）**——\n"
       "在 H=1024 这个宽度上，稠密两个轴都占优：精度 0.312 vs 0.280，墙钟 1.00× vs 0.719×。\n"
       "两行来自两次独立 ABBA，各自 dense 基线不同（62.41 vs 59.09），**只比较行内比值**。")
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("README H=1024 sentence sourced")
