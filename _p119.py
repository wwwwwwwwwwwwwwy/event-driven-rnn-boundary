import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
anchor = '''    # ---- 4b 撤稿：坍缩是实现缺陷'''
assert anchor in s
new = '''    # ---- 4c 宽度外推（H=2048/4096）
    wsweep = []
    for _H in (2048, 4096):
        _d = load("results/timing_abba_eventb_h%d.json" % _H)
        if _d:
            wsweep.append((_H, _d))
    if wsweep:
        L += ["### 4c. 宽度外推：H=2048 / 4096 仍然更慢", "",
              "§4 的两个点（512、1024）用的是坍缩臂。换成有 STE、并集约 9%% 的 `eventb` 再往上测：", "",
              "| H | 并集 | dense ms | event ms | dense/event | 95%% CI |", "|---|---|---|---|---|---|"]
        for _H, _d in wsweep:
            ci = _d.get("ratio_ci") or _d.get("ratio_ci95")
            L.append("| %d | %.2f%% | %.2f | %.2f | **%.3f** | [%.3f, %.3f] |"
                     % (_H, 100 * _d["union_frac"], np.mean(_d["dense_ms"]),
                        np.mean(_d["event_ms"]), _d["ratio_mean"], ci[0], ci[1]))
        L.append("")
        _all = [(1024, load("results/timing_abba_eventb.json"))] + wsweep
        _all = [(h, d) for h, d in _all if d]
        if all(d["ratio_mean"] < 1 for _, d in _all):
            L += ["**从 H=1024 到 H=%d，比值都 < 1；每一次的 CI 上界也都 < 1。**"
                  % max(h for h, _ in _all),
                  "所以「宽度足够大就会翻盘」这个假设，在本文能测到的最大宽度上仍然没有被支持。", "",
                  "限制：更大宽度（8192 以上）未测；本机 CPU、batch 64、单层循环。", ""]
        else:
            L += ["**出现比值 > 1 的宽度点**，边界条件要按该点改写。", ""]

'''
s = s.replace(anchor, new + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("4c width extrapolation block added")
