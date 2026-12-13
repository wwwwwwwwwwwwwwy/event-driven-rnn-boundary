import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
i=s.find("    # ---- 5 样本效率轴")
j=s.find("    # ---- 6 参数")
assert 0<=i<j
new = '''    # ---- 5 样本效率轴
    pau = load("results/pareto_acc_union.json")
    lm0 = load("results/balance_lambda0.json")
    L += ["## 5. 样本效率轴：精度不随放电率上升", ""]
    ex_rows = [r for r in (pau or []) if r["arch"].startswith("eventx")]
    if ex_rows:
        L += ["逐单元越阈机制（eventx）在 H=1024、900 步、lr=5e-4、3 seeds 下的实测：", "",
              "| f（每对放电率） | acc | 并集 | 相对 f=0.2% |", "|---|---|---|---|"]
        base_u = None
        for f in (0.002, 0.005, 0.01):
            rs = [r for r in ex_rows if r["arch"] == "eventx@%g" % f]
            if not rs:
                continue
            a = np.mean([r["acc"] for r in rs]); u = np.mean([r["union"] for r in rs])
            if base_u is None:
                base_u = u
            L.append("| %g%% | %.3f | %.1f%% | %.2f× |"
                     % (100 * f, a, 100 * u, u / base_u))
        L += ["", "**放电率提高 5 倍，精度没有上升（0.160 → 0.138），而并集翻了 2.4 倍。**",
              "",
              "所以这个任务的瓶颈不是「放电太少」——增加活跃单元不换来精度，只换来计算量。",
              "这直接否掉了「提高稀疏度阈值就能改善」的直觉。", ""]
    else:
        L += ["（尚未测出干净的 eventx 数据。）", ""]

    L += ["### 5a. 抗坍缩（负载均衡）的比较：未能干净归因", "",
          "为压住 §4b 的坍缩，实现了 `EventBalRNN`（每单元可学习阈值偏置 + 负载均衡损失），",
          "但三次修正都没能让它成为可归因的对照：", "",
          "| 版本 | 问题 | 结果 |", "|---|---|---|",
          "| v1 无 STE，bias 与主干同 lr | 缺替代梯度 + Adam 把 bias 推乱 | acc 0.069（λ=1.0） |",
          "| v2 补 STE，bias 单独 lr=1e-5 | |bias| 稳在 0.0005 | acc 0.059（5 seeds） |",
          "| v3 λ=0（数学上应等价于基线） | 仍不复现基线 | acc 0.059 / 并集 4.0% vs 基线 0.160 / 2.15% |", "",
          "**λ=0 时两者应当等价，却没有。** 说明 `EventBalRNN` 与 `EventRNN` 之间还有未隔离的行为差异，",
          "因此这条臂的 5 个 run 全部隔离到 `results/pareto_buggy_eventb.json`，**不进结论**。", "",
          "这是本文的一处明确失败：抗坍缩假设**没有得到检验**，而不是被否证。", ""]

'''
s = s[:i] + new + s[j:]
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("section 5 rewritten honestly")
