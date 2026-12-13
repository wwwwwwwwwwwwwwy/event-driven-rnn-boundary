import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
anchor = '''    L += ["### 5a. 抗坍缩（负载均衡）的比较：未能干净归因", "",'''
assert anchor in s
insert = '''    fa = load("results/final_acc_union.json")
    if fa:
        def cell(arch, lam):
            rs = [r for r in fa if r["arch"] == arch and abs(r["lam"] - lam) < 1e-9]
            if not rs: return None
            return (np.mean([r["acc"] for r in rs]), np.mean([r["union"] for r in rs]), len(rs))
        cx = cell("eventx@0.002", 0.0)
        cb0 = cell("eventb@0.002", 0.0)
        cb1 = cell("eventb@0.002", 1.0)
        L += ["### 5d. 同一训练脚本下的三臂对照（含等价性回归测试）", "",
              "为排除「不同脚本」这个混杂，三臂用**完全相同**的训练代码（同 lr、同 clip=1.0、同 seeds）：", "",
              "| 臂 | 含义 | acc | 并集 | n |", "|---|---|---|---|---|"]
        for lbl, c in (("eventx（基线）", cx), ("eventb λ=0（应等价于基线）", cb0),
                       ("eventb λ=1（负载均衡）", cb1)):
            if c:
                L.append("| %s | — | %.3f | %.1f%% | %d |" % (lbl, c[0], 100 * c[1], c[2]))
        L.append("")
        if cx and cb0:
            d = cb0[0] - cx[0]
            if abs(d) <= 0.02:
                L += ["**等价性回归测试通过**：λ=0 的 eventb 与 eventx 相差 %+.3f（在 ±0.02 内）。" % d,
                      "这说明两者实现等价，后面 λ=1 的差值可以归因于负载均衡。", ""]
            else:
                L += ["**等价性回归测试失败**：λ=0 与基线相差 %+.3f，超出 ±0.02。" % d,
                      "说明两者仍有未隔离的实现差异，**λ=1 的差值不可归因**。", ""]
        if cb0 and cb1 and cx and cb0 and abs(cb0[0] - cx[0]) <= 0.02:
            d1 = cb1[0] - cb0[0]
            if d1 > 0.02:
                L += ["> **负载均衡有效**：acc %+.3f，代价是并集 %.1f%% → %.1f%%。"
                      % (d1, 100 * cb0[1], 100 * cb1[1]), ""]
            elif d1 >= -0.02:
                L += ["> **负载均衡无净收益**：acc %+.3f，并集 %.1f%% → %.1f%%。"
                      % (d1, 100 * cb0[1], 100 * cb1[1]), ""]
            else:
                L += ["> **负载均衡有害**：acc %+.3f，并集 %.1f%% → %.1f%%。"
                      % (d1, 100 * cb0[1], 100 * cb1[1]), ""]

'''
s = s.replace(anchor, insert + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("5d with equivalence regression test added")
