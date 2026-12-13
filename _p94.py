import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old_t = '''    L += ["## 5. 样本效率轴：精度不随放电率上升", ""]'''
new_t = '''    L += ["## 5. 样本效率轴：在坍缩臂上，精度不随放电率上升", ""]'''
assert old_t in s
s = s.replace(old_t, new_t, 1)
old_a = '''        L += ["逐单元越阈机制（eventx）在 H=1024、900 步、lr=5e-4、3 seeds 下的实测：", "",'''
new_a = '''        L += ["**先划清范围**：下表 9 个 run 全部来自 `eventx`——即**没有 STE 的坍缩臂**。",
              "在 §5a 的四格对照里，有 STE 的 `eventb` 在同一 f=0.2% 给出 0.280 @ 9.6%，",
              "所以「精度不随放电率上升」是**坍缩臂的性质，不是这条机制的性质**。",
              "有 STE 的臂只测了 f=0.2%，更高放电率尚未测。", "",
              "坍缩臂（`eventx`）在 H=1024、900 步、lr=5e-4、3 seeds 下的实测：", "",'''
assert old_a in s
s = s.replace(old_a, new_a, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("5 title scoped + caveat inserted")
