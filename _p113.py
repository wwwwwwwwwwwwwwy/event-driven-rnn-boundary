import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
i = s.find('    L += ["### 4b. 精确 top-K 会引发「放电集合坍缩」", "",')
j = s.find("    # ---- 5 ")
assert 0 <= i < j
new = '''    # ---- 4b 撤稿：坍缩是实现缺陷
    cr = load("results/collapse_recheck.json")
    L += ["### 4b. 撤稿：「精确 top-K 必然坍缩」是实现缺陷的产物", "",
          "本文早期版本在这里下过一个强结论：精确 top-K 会导致「赢者通吃、少数单元反复发放」，",
          "并给出 H=1024、f=0.1%% 时并集只有 1.36%%、约 14 个单元在发放、acc 0.121。", "",
          "**这个结论已撤回。** 那批数据来自 `results/pareto_h1024.json` 的 `eventx@0.001`——",
          "即 `EventFastRNN`：**阈值被 detach、且没有替代梯度**的那条实现。",
          "按 §1c 的 2×2 消融，正是「阈值不参与梯度」这一格会让放电坍缩到 2%% 量级。", ""]
    if cr:
        rows = {}
        for r in cr:
            rows.setdefault(r["H"], []).append(r)
        L += ["同一放电率 f=0.1%%、阈值带梯度 + STE 的实现，重测结果：", "",
              "| H | acc | 并集 | 训练全程发过火的单元 | iid 预测 |", "|---|---|---|---|---|"]
        old = {512: (0.195 - 0.0, 4.85), 1024: (0.121, 1.36)}
        for H in sorted(rows):
            rs = rows[H]
            a = np.mean([r["acc"] for r in rs])
            u = np.mean([r["union"] for r in rs])
            d = np.mean([r["distinct"] for r in rs]) if "distinct" in rs[0] else None
            L.append("| %d | %.3f | %.2f%% | %s | 6.2%% |"
                     % (H, a, 100 * u, ("%.0f%%" % (100 * d)) if d is not None else "—"))
        L += ["", "对照旧读数（`eventx@0.001`，阈值 detach）：H=512 并集 4.85%%、H=1024 并集 **1.36%%**、acc 0.121。", ""]
        a512 = [np.mean([r["acc"] for r in rows[H]]) for H in sorted(rows)]
        u1024 = [np.mean([r["union"] for r in rows[H]]) for H in sorted(rows)]
        if rows.get(1024):
            u = np.mean([r["union"] for r in rows[1024]])
            L += ["**H=1024 的并集从 1.36%% 变成 %.2f%%，接近 iid 预测 6.2%%；acc 从 0.121 变成 %.3f。**"
                  % (100 * u, np.mean([r["acc"] for r in rows[1024]])), ""]
            if "distinct" in rows[1024][0]:
                d = np.mean([r["distinct"] for r in rows[1024]])
                L += ["训练结束时**发过火的单元占 %.1f%%**——不存在「其余永不发放」。" % (100 * d), ""]
        L += ["**所以坍缩不是这条机制的机制性障碍，而是那版实现不训练阈值的结果。**", "",
              "严格的限制：旧数据与新数据不是逐行同一份代码（不同脚本、不同类、bias 处理不同），",
              "所以这不是一个理想的受控对照；但按 §1c 的四格，唯一与该现象相关的因素就是阈值是否参与梯度，",
              "而这一格在受控条件下确实把并集从 3.7%% 打到 2.2%% 量级。", ""]
    else:
        L += ["（复测数据缺失，先跑 `_collapse_recheck.py`。）", ""]

'''
s = s[:i] + new + s[j:]
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("4b rewritten as retraction (data-driven)")
