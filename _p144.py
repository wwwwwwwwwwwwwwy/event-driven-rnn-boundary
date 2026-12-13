import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
i = s.find('    L += ["## 4. 「大宽度会翻盘」被否证", "",')
j = s.find('    # ---- 4b 撤稿：坍缩是实现缺陷')
assert 0 <= i < j
new = '''    # ---- 4 宽度与墙钟（只吃 ABBA 数据）
    _ab = []
    for _lbl, _p in (("H=512 · eventb（ABBA）", "results/timing_abba_eventb_h512.json"),
                     ("H=512 · eventx（ABBA）", "results/timing_abba_eventx_h512.json"),
                     ("H=1024 · eventx（ABBA）", "results/timing_abba.json"),
                     ("H=1024 · eventb（ABBA）", "results/timing_abba_eventb.json")):
        _d = load(_p)
        if _d and "ratio_mean" in _d:
            _ab.append((_lbl, _d))
    L += ["## 4. 墙钟随宽度的走向（只用 ABBA 数据）", ""]
    if _ab:
        L += ["同进程 ABBA、独占 CPU、8 块 × 120 步（H=4096 的点见 §4c）：", "",
              "| 配置 | 并集 | dense ms | event ms | dense/event |", "|---|---|---|---|---|"]
        for _lbl, _d in _ab:
            _u = _d.get("union_frac")
            _dm = np.mean(_d["dense_ms"]) if "dense_ms" in _d else _d.get("dense_mean")
            _em = np.mean(_d["event_ms"]) if "event_ms" in _d else _d.get("event_mean")
            L.append("| %s | %s | %.2f | %.2f | **%.3f** |"
                     % (_lbl, ("%.2f%%" % (100 * _u)) if _u is not None else "—",
                        _dm, _em, _d["ratio_mean"]))
        L += ["", "比值随宽度单调上行：H=512 更慢 → H=4096 反超（§4c）。", ""]
    else:
        L += ["（H=512 的 ABBA 尚未跑：`$env:H=512; $env:OUT_JSON='results/timing_abba_eventb_h512.json'; $PY _abba_b.py`）", ""]
    L += ["**撤稿：旧的「H=512 = 0.748×」不是 ABBA 测量。**",
          "那一行来自 `results/dense_h512_lr.json` 与 `results/event_h512_lr.json`——两次**学习率扫描**，",
          "各自取 acc 最高的一行拼在一起；而且事件臂是 `eventf@0.01`（阈值控制器版，并集 9.16%），",
          "不是本表使用的精确 top-K 实现。所以 0.748 既不是同进程交错计时，也不是同一条臂。",
          "这正是 §1b 定义的错误类型（两个不同来源塞进一行），已从表中撤下。", "",
          "机理（与 §5b 的分解一致）：并集几乎不随宽度变（8.66% @1024 → 8.33% @4096），",
          "而稠密的 O(H²) matmul 在长，固定开销占比下降，所以比值单调上行。", ""]

'''
s = s[:i] + new + s[j:]
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§4 rewritten: ABBA-only + explicit retraction of 0.748")
