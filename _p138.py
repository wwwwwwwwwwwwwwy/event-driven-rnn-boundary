import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''                  "并集提高 4 倍，比值从 0.816 掉到 %.3f——**稠密在两个轴上都占优**：" % tb0["ratio_mean"],
                  "精度 0.312 vs 0.280，墙钟 1.00× vs %.3f×。" % tb0["ratio_mean"], ""]'''
new = '''                  "并集提高 4 倍，比值从 0.816 掉到 %.3f——在这个宽度上**稠密两个轴都占优**：" % tb0["ratio_mean"],
                  "精度 0.312 vs 0.280，墙钟 1.00× vs %.3f×。" % tb0["ratio_mean"], ""]
        _h4096 = load("results/timing_abba_eventb_h4096.json")
        _h4096b = load("results/timing_abba_eventb_h4096_seed1.json")
        if _h4096:
            _txt = ["**但宽度会把它翻回来。** 同一机制在 H=4096（并集 %.2f%%）实测：dense %.2f ms、"
                    "事件臂 %.2f ms、比值 **%.3f** [%.3f, %.3f]。"
                    % (100 * _h4096["union_frac"], np.mean(_h4096["dense_ms"]),
                       np.mean(_h4096["event_ms"]), _h4096["ratio_mean"],
                       _h4096["ratio_ci"][0], _h4096["ratio_ci"][1])]
            if _h4096b:
                _txt.append("第二次独立跑（换 seed）：**%.3f** [%.3f, %.3f]。"
                            % (_h4096b["ratio_mean"], _h4096b["ratio_ci"][0], _h4096b["ratio_ci"][1]))
            _txt.append("所以本文的边界条件是：**H≤2048 事件臂更慢，H=4096 更快约 %.0f%%**（详见 §4c）。"
                        % (100 * (_h4096["ratio_mean"] - 1)))
            L += _txt + [""]'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§0 now carries the width flip")
