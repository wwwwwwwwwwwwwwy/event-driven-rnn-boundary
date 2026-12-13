import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
fixes = [
# A. 百分比方向：(dense-event)/event 改成 (dense-event)/dense
('"2. **墙钟**：H≤2048 时事件臂**全部更慢**（0.534 / 0.618 / 0.719 / 0.816 / 0.924）；**H=4096 时更快 5~7.5%**，两次独立 ABBA 复现（§4、§4c）。"',
 '"2. **墙钟**：H≤2048 时事件臂**全部更慢**（0.534 / 0.618 / 0.719 / 0.816 / 0.924）；**H=4096 时事件臂比稠密少用 4.8%~7.0% 的时间**，两次独立 ABBA 复现（§4、§4c）。"'),
('_txt.append("所以本文的边界条件是：**H≤2048 事件臂更慢，H=4096 快 5.0%~7.5%**（详见 §4c）。")',
 '_txt.append("所以本文的边界条件是：**H≤2048 事件臂更慢，H=4096 事件臂省 %.1f%%~%.1f%% 的时间**"\n                        "（详见 §4c）。" % (100 * (1 - 1 / max(_h4096["ratio_mean"], _h4096b["ratio_mean"] if _h4096b else _h4096["ratio_mean"])),\n                                          100 * (1 - 1 / min(_h4096["ratio_mean"], _h4096b["ratio_mean"] if _h4096b else _h4096["ratio_mean"]))))'),
# A2. §4c 的范围也用 (dense-event)/dense
('''                L += ["**两次独立跑（不同 seed、不同块数）都 > 1，结论可当作成立。**",
                      "边界条件：**在 H=4096、batch 64、并集约 8%% 时，事件臂比稠密快 %.1f%%~%.1f%%**；"
                      % (100 * (_lo - 1), 100 * (_hi - 1)),''',
 '''                L += ["**两次独立跑（不同 seed、不同块数）都 > 1，结论可当作成立。**",
                      "边界条件：**在 H=4096、batch 64、并集约 8%% 时，事件臂比稠密少用 %.1f%%~%.1f%% 的时间**；"
                      % (100 * (1 - 1 / _hi), 100 * (1 - 1 / _lo)),'''),
# B. §2 的 0.1% 错位
('"也就是说 f 从 0.1%% 增到 5%%，有效 batch 从 %.1f 掉到 %.1f——"',
 '"也就是说 f 从 %.2f%% 增到 %.1f%%，有效 batch 从 %.1f 掉到 %.1f——"'),
('              % (bf["rows"][0]["b_eff"], bf["rows"][-1]["b_eff"]),',
 '              % (100 * bf["rows"][0]["f"], 100 * bf["rows"][-1]["f"],\n                 bf["rows"][0]["b_eff"], bf["rows"][-1]["b_eff"]),'),
]
for a, b in fixes:
    assert a in s, a[:60]
    s = s.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("A/B fixed")
