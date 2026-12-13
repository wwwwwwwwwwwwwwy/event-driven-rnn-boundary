import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''                  "| 臂 | 并集 | ms/step | dense/event |", "|---|---|---|---|",
                  "| dense | 100%% | %.2f ± %.2f | 1 |"
                  % (abba["dense_mean"], abba["dense_sd"]),
                  "| eventx@0.002 | 2.2%% | %.2f ± %.2f | 0.816 |"
                  % (abba["event_mean"], abba["event_sd"]),
                  "| eventb@0.002 | %.2f%% | %.2f ± %.2f | **%.3f** |"
                  % (100 * tb0["union_frac"], np.mean(tb0["event_ms"]),
                     np.std(tb0["event_ms"], ddof=1), tb0["ratio_mean"]), "",'''
new = '''                  "| 臂 | 并集 | dense ms（**同一次** ABBA） | event ms | dense/event |",
                  "|---|---|---|---|---|",
                  "| eventx@0.002 | 2.2%% | %.2f ± %.2f | %.2f ± %.2f | %.3f |"
                  % (abba["dense_mean"], abba["dense_sd"],
                     abba["event_mean"], abba["event_sd"], abba["ratio_mean"]),
                  "| eventb@0.002 | %.2f%% | %.2f ± %.2f | %.2f ± %.2f | **%.3f** |"
                  % (100 * tb0["union_frac"],
                     np.mean(tb0["dense_ms"]), np.std(tb0["dense_ms"], ddof=1),
                     np.mean(tb0["event_ms"]), np.std(tb0["event_ms"], ddof=1),
                     tb0["ratio_mean"]), "",
                  "两行来自**两次独立的 ABBA**，各自的 dense 基线不同（%.2f vs %.2f）。"
                  % (abba["dense_mean"], np.mean(tb0["dense_ms"])),
                  "所以只比较**行内比值**，不要跨行比绝对毫秒。", "",'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("row-consistent table")
