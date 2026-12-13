import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
old = '''        if pr:
            L += ["配对 Δacc（dense − block@8）= **%+.4f**，95%% CI [%+.4f, %+.4f]，n=%d。"
                  % (pr["diff"], pr["ci95"][0], pr["ci95"][1], pr["n"]), ""]'''
new = '''        if pr:
            # 同时给 bootstrap CI 与配对 t 检验 CI（verifier 指出两者结论不同）
            runs = bsum.get("runs", []) if bsum else []
            dd = []
            for sd in sorted({r["seed"] for r in runs if r["arch"] == "dense"}):
                dv = [r["acc"] for r in runs if r["arch"] == "dense" and r["seed"] == sd]
                bv = [r["acc"] for r in runs if r["arch"].startswith("block") and r["seed"] == sd]
                if dv and bv:
                    dd.append(dv[0] - bv[0])
            L += ["配对 Δacc（dense − block@8）= **%+.4f**，n=%d。" % (pr["diff"], pr["n"]), "",
                  "但两种区间的结论不同，必须都报：", "",
                  "| 方法 | 95%% CI | 是否含 0 |", "|---|---|---|",
                  "| percentile bootstrap（10000 次） | [%+.4f, %+.4f] | %s |"
                  % (pr["ci95"][0], pr["ci95"][1], "不含" if not pr["ci_crosses_0"] else "含")]
            if len(dd) >= 3:
                import math as _m
                mu = sum(dd) / len(dd)
                sd_ = (sum((x - mu) ** 2 for x in dd) / (len(dd) - 1)) ** 0.5
                tc = 2.365 if len(dd) == 8 else 2.447
                lo_t, hi_t = mu - tc * sd_ / _m.sqrt(len(dd)), mu + tc * sd_ / _m.sqrt(len(dd))
                tstat = mu / (sd_ / _m.sqrt(len(dd)))
                L.append("| 配对 t 检验（df=%d） | [%+.4f, %+.4f] | %s |"
                         % (len(dd) - 1, lo_t, hi_t, "不含" if (lo_t > 0 or hi_t < 0) else "**含**"))
                rev = sum(1 for x in dd if x > 0)
                L += ["", "**配对 t 统计量 = %.2f；%d/%d 个种子方向相反。**"
                      % (tstat, rev, len(dd))]'''
assert old in s
s = s.replace(old, new)

# 结论句降级
s = s.replace('''            elif pr["diff"] < 0:
                L += ["> **CI 不含 0 且方向为负（dense − block < 0）：块级稀疏的精度显著更高。**",
                      "> 结合墙钟 %.3f×（CI 不含 1），**它在两个维度上同时优于稠密——这是帕累托改进。**"
                      % babba["block8"]["ratio_vs_dense"][0],
                      "> 这是本项目唯一一个双向占优的结果。", ""]''',
'''            elif pr["diff"] < 0:
                L += ["> **谨慎结论**：点估计上块级稀疏更快（墙钟 CI 不含 1，稳健）且精度略高；",
                      "> 但精度这一半**只在 bootstrap 下成立**，配对 t 检验的 CI 含 0、且有种子反向。",
                      "> 所以只能说「**墙钟稳健更快，精度不劣于稠密（边缘）**」，不能声称"显著更好"。", ""]''')
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("0b downgraded with both CIs")
