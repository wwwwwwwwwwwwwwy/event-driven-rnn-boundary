import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''            if _allpos and sum(1 for l, d in _runs if "4096" in l) >= 2:
                L += ["**两次独立跑（不同 seed、不同块数）都 > 1，结论可以当作成立。**",
                      "边界条件：**在 H=4096、batch 64、并集约 8%% 时，事件臂比稠密快约 %.0f%%**；"
                      % (100 * (_p0["ratio_mean"] - 1)),
                      "在 H≤1024 时仍为负（0.719~0.816）。交叉点在 2048 与 4096 之间。", ""]'''
new = '''            if _allpos and sum(1 for l, d in _runs if "4096" in l) >= 2:
                _r4096 = [d["ratio_mean"] for l, d in _runs if "4096" in l]
                _lo, _hi = min(_r4096), max(_r4096)
                L += ["**两次独立跑（不同 seed、不同块数）都 > 1，结论可当作成立。**",
                      "边界条件：**在 H=4096、batch 64、并集约 8%% 时，事件臂比稠密快 %.1f%%~%.1f%%**；"
                      % (100 * (_lo - 1), 100 * (_hi - 1)),
                      "在 H≤2048 时仍为负。交叉点在 2048 与 4096 之间。", ""]
                _e1 = load("results/timing_abba_eventb_h4096_seed1.json")
                if _e1 and "acc_dense" in _e1:
                    L += ["**精度这一轴在 H=4096 上是作废的，必须写明**：那次跑 960 步后测到",
                          "dense acc **%.3f**、事件臂 acc **%.3f**。" % (_e1["acc_dense"], _e1["acc_event"]),
                          "但 dense 在 H=4096 仍用为 H=1024 调的 lr=1e-4，**根本没学会**",
                          "（%.3f ≈ 随机基线 0.0625），而事件臂用 5e-4。" % _e1["acc_dense"],
                          "按本项目自己的纪律（对比前先把稠密臂 lr 调到能学会），",
                          "所以 **H=4096 只有墙钟结论，没有精度结论**；", "",
                          "「更快且同样准」这句话在 H=4096 **不能说**。", ""]'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§4c: range + accuracy caveat")
