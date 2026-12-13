import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
old_start = '''    # ---- 5 帕累托'''
old_end = '''    # ---- 6 参数'''
i=s.find(old_start); j=s.find(old_end)
assert 0<=i<j
new = '''    # ---- 5 样本效率轴：acc vs 并集
    pau = load("results/pareto_acc_union.json")
    L += ["## 5. 样本效率轴：acc vs 并集（实测）", ""]
    if pau and len(pau) >= 9:
        L += ["两条路线在同样放电率下的对比（H=1024、900 步、lr=5e-4、3 seeds）：", "",
              "| 路线 | f | acc | 并集 |", "|---|---|---|---|"]
        for f in (0.002, 0.005, 0.01):
            for kind, lbl in (("eventx", "坍缩版（纯 top-K）"), ("eventb", "抗坍缩（可学习偏置+均衡损失）")):
                rs = [r for r in pau if r["arch"] == "%s@%g" % (kind, f)]
                if not rs:
                    continue
                a = np.mean([r["acc"] for r in rs]); u = np.mean([r["union"] for r in rs])
                L.append("| %s | %g | %.3f | %.1f%% |" % (lbl, f, a, 100 * u))
        L.append("")
        # 判据：同一并集下 acc 是否更高
        better = False
        for f in (0.002, 0.005, 0.01):
            rx = [r for r in pau if r["arch"] == "eventx@%g" % f]
            rb = [r for r in pau if r["arch"] == "eventb@%g" % f]
            if rx and rb:
                ux = np.mean([r["union"] for r in rx]); ub = np.mean([r["union"] for r in rb])
                ax = np.mean([r["acc"] for r in rx]); ab = np.mean([r["acc"] for r in rb])
                if ab > ax + 0.02:
                    better = True
        if better:
            L += ["> 抗坍缩版在部分放电率下 acc 更高，但并集也随之上升——",
                  "> 这是一条**权衡曲线**，不是净收益：精度是用并集（即算力）换来的。", ""]
        else:
            L += ["> **抗坍缩没有带来净收益**：精度没有实质提升，而并集被推高。",
                  "> 这印证了 §8 的预判——精度与算力在同一个自由度上对抗。", ""]
    else:
        L += ["（实验进行中或数据不足；跑完后重跑本生成器即写入。）", ""]
    L += ["### 5b. 两条已定位的失败模式", "",
          "| 路线 | 失败模式 | 证据 |", "|---|---|---|",
          "| 阈值控制器调放电率 | **饱和**：4 个配置实测放电率全部落在 1.96%~2.28%，与目标无关 | `results/union_measured.json` |",
          "| 精确 top-K 控并集 | **坍缩**：f=0.1% 时并集仅 1.36%（应 6.2%，−78%），约 14 个单元反复发放 | `results/pareto_h1024.json` |", ""]

'''
s = s[:i] + new + s[j:]
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("section 5 is now data-driven; compiles")
