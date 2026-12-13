import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''        L += ["**此前报告的「快 1.115×」已撤回。** 那是在团队子代理抢占 CPU 的情况下测的：",
              "同一 dense 配置先后测出 52.47 与 66.60 ms/step（膨胀 27%）。", ""]'''
new = '''        tb0 = load("results/timing_abba_eventb.json")
        sc0 = load("results/selection_cost.json")
        if tb0:
            L += ["**更稀疏的配置反而更慢。** 把并有 STE 的 `eventb` 换上去（并集 %.2f%%）："
                  % (100 * tb0["union_frac"]), "",
                  "| 臂 | 并集 | ms/step | dense/event |", "|---|---|---|---|",
                  "| dense | 100%% | %.2f ± %.2f | 1 |"
                  % (abba["dense_mean"], abba["dense_sd"]),
                  "| eventx@0.002 | 2.2%% | %.2f ± %.2f | 0.816 |"
                  % (abba["event_mean"], abba["event_sd"]),
                  "| eventb@0.002 | %.2f%% | %.2f ± %.2f | **%.3f** |"
                  % (100 * tb0["union_frac"], np.mean(tb0["event_ms"]),
                     np.std(tb0["event_ms"], ddof=1), tb0["ratio_mean"]), "",
                  "并集提高 4 倍，比值从 0.816 掉到 %.3f——**稠密在两个轴上都占优**：" % tb0["ratio_mean"],
                  "精度 0.312 vs 0.280，墙钟 1.00× vs %.3f×。" % tb0["ratio_mean"], ""]
        if sc0:
            L += ["**为什么慢**（前向分解）：选择（kthvalue）占完整前向的 %.0f%%；",
                  "把选择成本归零后，传播仍是稠密的 %.2f 倍。"
                  % (100 * (sc0["eventb_full"] - sc0["eventb_nosel"]) / sc0["eventb_full"],
                     sc0["eventb_nosel"] / sc0["dense"]),
                  "两个来源都是 O(BH) 量级，与稀疏度无关。", ""]
        L += ["**此前报告的「快 1.115×」已撤回。** 那是在团队子代理抢占 CPU 的情况下测的：",
              "同一 dense 配置先后测出 52.47 与 66.60 ms/step（膨胀 27%）。", ""]'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§0 updated with eventb row and selection-cost line")
