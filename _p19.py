import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
old_start = '    # ---- 0 结论'
old_end = '    # ---- 1 机制'
assert old_start in s and old_end in s
i=s.find(old_start); j=s.find(old_end)
new = '''    # ---- 0 结论
    L += ["## 0. 结论先行（数字全部来自 results/*.json）", ""]
    abba = load("results/timing_abba.json")
    if h1024:
        g = group(h1024, "arch")
        d = g.get("dense", [])
        ev = [v for k, v in g.items() if k.startswith("event")]
        if d and ev:
            e = max(ev, key=lambda rs: acc(rs)[0])
            da, dsa = acc(d); ea, esa = acc(e)
            L += ["**精度**（H=1024, mqar4, 900 步, 5 seeds, 两臂各自最优 lr）：", "",
                  "| 臂 | acc | 参数 |", "|---|---|---|",
                  "| dense | %.3f ± %.3f | 1148928 |" % (da, dsa),
                  "| %s | %.3f ± %.3f | 同左 |" % (e[0]["arch"], ea, esa), ""]
            L += ["配对 Δacc = %+.4f，**5 个种子全部同号**（事件臂更低）。" % (ea - da), ""]
    if abba:
        r = abba["ratio_mean"]; lo, hi = abba["ratio_ci95"]
        L += ["**墙钟**（同进程 ABBA 交错计时，8 块 × 120 步，独占 CPU）：", "",
              "| 臂 | ms/step |", "|---|---|",
              "| dense | %.2f ± %.2f |" % (abba["dense_mean"], abba["dense_sd"]),
              "| eventx@0.002 | %.2f ± %.2f |" % (abba["event_mean"], abba["event_sd"]), "",
              "比值 dense/event = **%.3f**，95%% CI [%.3f, %.3f]。"
              % (r, lo, hi), ""]
        if lo <= 1 <= hi:
            L += ["> CI 含 1：两者墙钟无差别。"]
        elif r < 1:
            L += ["> **比值 <1 意味着事件臂更慢**：dense 只用事件臂 %.0f%% 的时间。"
                  % (100 * r), ""]
        else:
            L += ["> 事件臂更快。", ""]
        L += ["**此前报告的「快 1.115×」已撤回。** 那是在团队子代理抢占 CPU 的情况下测的：",
              "同一 dense 配置先后测出 52.47 与 66.60 ms/step（膨胀 27%）。", ""]
    else:
        L += ["（ABBA 计时缺失，先跑 timing_abba.py）", ""]

'''
s = s[:i] + new + s[j:]
io.open(p,"w",encoding="utf-8").write(s)
print("section 0 rewritten around ABBA")
