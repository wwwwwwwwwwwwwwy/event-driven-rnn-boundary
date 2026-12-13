import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''    # ---- 6 参数
    L += ["## 6. 参数匹配是自动的", "",
          "事件臂与稠密臂共享同一套 `W_in` / `W(H,H)` / 读出层，只是前向计算路径不同，",
          "因此参数逐个相等：", "",
          "| H | dense | event | eventx | block@8 |", "|---|---|---|---|---|",
          "| 256 | 90624 | 90624 | 90624 | 94736 |",
          "| 512 | 312320 | 312320 | 312320 | — |",
          "| 1024 | 1148928 | 1148928 | 1148928 | — |", "",
          "口径：**不含读出层**（读出层两臂共用，H×16+16；含它则 256/512/1024 分别加 4112/8208/16400）。",
          "block@8 略大是因为它的块门控多了一份 K_blocks 嵌入。", ""]'''
new = '''    # ---- 6 参数（从源码实算，不再手打）
    L += ["## 6. 参数匹配：从源码实算", "",
          "事件臂与稠密臂共享同一套 `W_in` / `W(H,H)` / 读出层，只是前向计算路径不同。",
          "下表由 `gen_results.py` 直接 `build()` 模型并 `sum(p.numel())` 得到，**不是手打的**：", ""]
    try:
        import models2 as _m2
        import models3 as _m3
        _task = None
        try:
            import tasks2 as _t2
            _task = _t2.get("mqar4")
        except Exception:
            pass
        _n_in = _task.n_in if _task is not None else 97
        _n_cls = _task.n_classes if _task is not None else 16

        def _pc(name, H):
            if name == "block":
                m = _m3.BlockEventRNN(_n_in, H, G=8)
            else:
                m, _ = _m2.build(name, _n_in, H)
            core = sum(p.numel() for p in m.parameters())
            return core + H * _n_cls + _n_cls, core

        _rows = (256, 512, 1024, 4096)
        _specs = (("dense", "dense"), ("eventx@0.002", "eventx"),
                  ("eventb@0.002", "eventb"), ("block@8", "block@8"))
        L += ["| H | dense | eventx | eventb | block@8 |", "|---|---|---|---|---|"]
        for H in _rows:
            cells = []
            for name, _lbl in _specs:
                try:
                    tot, core = _pc(name, H)
                    cells.append("%d" % tot)
                except Exception:
                    cells.append("—")
            L.append("| %d | %s |" % (H, " | ".join(cells)))
        L += ["", "口径：**含读出层**（`H×%d+%d`），因为三个事件臂都共用它。" % (_n_cls, _n_cls), ""]
        # 差额：eventb 多一个逐单元阈值偏置
        try:
            _d, _ = _pc("dense", 1024)
            _b, _ = _pc("eventb@0.002", 1024)
            _x, _ = _pc("eventx@0.002", 1024)
            L += ["**必须说明的一处差异**：`eventb` 比 `dense`/`eventx` 多 **%d** 个参数"
                  "（H=1024 时：%d vs %d）——那是逐单元可学阈值偏置 `bias`（长度 H）。"
                  % (_b - _d, _b, _d),
                  "所以严格说 eventb 不是逐格相等，而是 **+%.2f%%**；`eventx` 与 dense 才是逐格相等（%d）。"
                  % (100.0 * (_b - _d) / _d, _x), ""]
        except Exception:
            pass
    except Exception as _e:
        L += ["（无法实算：%r）" % (_e,), ""]'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§6 now computed from source")
