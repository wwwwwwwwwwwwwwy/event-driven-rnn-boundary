import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
if "### 5e. 可用配置" in s:
    print("already"); raise SystemExit
anchor6 = "    # ---- 6 参数（从源码实算，不再手打）"
assert anchor6 in s
new = '''    # ---- 5e 可用配置的样本效率轴
    pfu = load("results/pareto_f_usable.json")
    if pfu:
        L += ["### 5e. 可用配置（阈值带梯度）的 acc-vs-并集", "",
              "§5 的曲线只覆盖坍缩臂。下面是**能被训练起来的那条配置**",
              "（`EventBalRNN`：STE + 阈值参与梯度、bias 冻结、H=1024、900 步、lr=5e-4、clip=1.0、3 seeds）。",
              "三点来自同一脚本 `_pareto_f.py`，同一口径：", "",
              "| f（每对放电率） | acc | 并集 | 每对实测率 | n |", "|---|---|---|---|---|"]
        _base_u = None
        for f in (0.002, 0.005, 0.01):
            rs = [r for r in pfu if abs(r["f"] - f) < 1e-12]
            if not rs:
                continue
            a = np.mean([r["acc"] for r in rs]); u = np.mean([r["union"] for r in rs])
            pr = np.mean([r["pair"] for r in rs])
            L.append("| %g%% | %.3f | %.2f%% | %.3f%% | %d |"
                     % (100 * f, a, 100 * u, 100 * pr, len(rs)))
        L.append("")
        _r2 = [r for r in pfu if abs(r["f"] - 0.002) < 1e-12]
        _r5 = [r for r in pfu if abs(r["f"] - 0.005) < 1e-12]
        _r10 = [r for r in pfu if abs(r["f"] - 0.01) < 1e-12]
        if _r2 and _r10:
            _a2 = np.mean([r["acc"] for r in _r2]); _a10 = np.mean([r["acc"] for r in _r10])
            _u2 = np.mean([r["union"] for r in _r2]); _u10 = np.mean([r["union"] for r in _r10])
            L += ["**读数**：放电率提 5 倍（并集 %.2f%% → %.2f%%，%.1f×），acc 从 %.3f 变到 %.3f（%+.3f）。"
                  % (100 * _u2, 100 * _u10, _u10 / _u2, _a2, _a10, _a10 - _a2),
                  "把它和稠密（acc 0.312、并集 100%%）放在同一张图上，就是这个机制的**样本效率边界**。", ""]
    else:
        L += ["（`results/pareto_f_usable.json` 缺失，先跑 `_pareto_f.py`。）", ""]

'''
s = s.replace(anchor6, new + anchor6, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§5e block added (conditional)")
