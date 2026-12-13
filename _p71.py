import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
old = '''        # 判据：同一并集下 acc 是否更高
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
                  "> 这印证了 §8 的预判——精度与算力在同一个自由度上对抗。", ""]'''
new = '''        # 三档判据（看数据前写死）：权衡曲线 / 无净收益 / 修法失败
        verdict = []
        for f in (0.002, 0.005, 0.01):
            rx = [r for r in pau if r["arch"] == "eventx@%g" % f]
            rb = [r for r in pau if r["arch"] == "eventb@%g" % f]
            if not rx or not rb:
                continue
            ax = np.mean([r["acc"] for r in rx]); ab = np.mean([r["acc"] for r in rb])
            ux = np.mean([r["union"] for r in rx]); ub = np.mean([r["union"] for r in rb])
            verdict.append((f, ax, ab, ux, ub, len(rx) + len(rb)))
        if verdict:
            L += ["| f | 坍缩版 acc | 抗坍缩 acc | 坍缩版并集 | 抗坍缩并集 | 判定 |", "|---|---|---|---|---|---|"]
            worse_both = 0
            for f, ax, ab, ux, ub, n in verdict:
                if ab > ax + 0.02:
                    v = "精度的提升 < 并集的上升 → 权衡"
                elif ab >= ax - 0.02:
                    v = "无净收益"
                else:
                    v = "**两维都更差**"
                    if ub >= ux:
                        worse_both += 1
                L.append("| %g | %.3f | %.3f | %.1f%% | %.1f%% | %s |"
                         % (f, ax, ab, 100 * ux, 100 * ub, v))
            L.append("")
            if worse_both == len(verdict):
                L += ["> **抗坍缩在两个维度上同时失败**：精度更低，并集反而更高。",
                      "> 所以样本效率轴的结论不是「权衡」，而是**这条修法本身不成立**——",
                      "> 负载均衡破坏了「少数单元专门负责」的稀疏编码，而 MQAR 这类任务恰恰需要特定单元组合来绑定。", ""]
            elif any(ab > ax + 0.02 for _, ax, ab, _, _, _ in verdict):
                L += ["> 抗坍缩在部分放电率下 acc 更高，但并集随之上升——**权衡曲线**，不是净收益。", ""]
            else:
                L += ["> 抗坍缩没有带来净收益：精度无实质提升，而并集被推高。", ""]'''
assert old in s
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("3-tier verdict logic added")
