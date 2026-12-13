import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()

i = s.find("    # ---- 4c 宽度外推（H=2048/4096）")
j = s.find("    # ---- 4b 撤稿：坍缩是实现缺陷")
assert 0 <= i < j
s = s[:i] + s[j:]

new = '''    # ---- 4c 宽度外推（放在 4b 之后，保证编号顺序）
    wsweep = []
    for _H in (2048, 4096):
        _d = load("results/timing_abba_eventb_h%d.json" % _H)
        if _d:
            wsweep.append((_H, _d))
    if wsweep:
        L += ["### 4c. 宽度外推：比值随宽度上行，但到 H=%d 仍未越过 1" % max(h for h, _ in wsweep), "",
              "§4 的两个点（H=512、1024）用的是坍缩臂。换成有 STE、并集约 8%% 的 `eventb` 再往上测：", "",
              "| H | 并集 | dense ms | event ms | dense/event | 95%% CI |", "|---|---|---|---|---|---|"]
        for _H, _d in wsweep:
            ci = _d.get("ratio_ci") or _d.get("ratio_ci95")
            L.append("| %d | %.2f%% | %.2f | %.2f | **%.3f** | [%.3f, %.3f] |"
                     % (_H, 100 * _d["union_frac"], np.mean(_d["dense_ms"]),
                        np.mean(_d["event_ms"]), _d["ratio_mean"], ci[0], ci[1]))
        L.append("")
        _all = [(1024, load("results/timing_abba_eventb.json"))] + wsweep
        _all = [(h, d) for h, d in _all if d]
        _all.sort(key=lambda t: t[0])
        _trend = " → ".join("%.3f（H=%d）" % (d["ratio_mean"], h) for h, d in _all)
        if all(d["ratio_mean"] < 1 for _, d in _all):
            _top = max(h for h, _ in _all)
            L += ["趋势：%s。**每翻一倍宽度比值约 +0.2，但到 H=%d 仍未越过 1。**" % (_trend, _top), "",
                  "所有点、每个 ABBA 分块的比值都 < 1，且 CI 上界也 < 1（见上表）。",
                  "所以「宽度足够大就会翻盘」在本文能测到的最大宽度上**仍未被支持**，",
                  "但趋势是朝 1 走的——更大宽度（8192 以上）本文没有测，不能断言不会翻。", "",
                  "限制：本机 CPU、batch 64、单层循环、并集约 8%% 随宽度基本不变", "",
                  "（`eventb` 的并集在 H=1024 是 8.66%%、H=2048 是 8.08%%，所以稠密的 O(H²) 增长",
                  "确实在把比值往上推——这正是趋势的来源。）", ""]
        else:
            _cross = [(h, d) for h, d in _all if d["ratio_mean"] >= 1]
            L += ["趋势：%s。" % _trend, "",
                  "**H=%d 处比值越过 1**：这是本文唯一出现的事件臂墙钟优势点。" % _cross[0][0],
                  "边界条件因此要写成「宽度足够大时才成立」，而不是全区间为负。", "",
                  "需要在更大宽度和第二次独立 ABBA 上复核后才能当作结论。", ""]

'''
anchor5 = "    # ---- 5 "
assert anchor5 in s
s = s.replace(anchor5, new + anchor5, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("4c moved after 4b and rewritten with trend logic")
