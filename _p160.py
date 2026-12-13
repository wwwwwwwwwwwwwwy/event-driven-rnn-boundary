import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old_start = '''                _e1 = load("results/timing_abba_eventb_h4096_seed1.json")'''
i = s.find(old_start)
j = s.find('            else:', i)
assert 0 <= i < j, (i, j)
new = '''                _acc4 = load("results/acc_h4096.json")
                _e1 = load("results/timing_abba_eventb_h4096_seed1.json")
                if _acc4:
                    _dk = [r for r in _acc4 if r["arch"] == "dense"]
                    _ev = [r for r in _acc4 if r["arch"].startswith("eventb")]
                    L += ["**精度轴：H=4096 单独做了 lr 校准**（seed 1、960 步、batch 64、eval n=256；",
                          "随机基线 0.0625）：", "",
                          "| 臂 | lr | acc | 并集 |", "|---|---|---|---|"]
                    for r in _acc4:
                        L.append("| %s | %g | %.3f | %.1f%% |"
                                 % (r["arch"], r["lr"], r["acc"], 100 * r["union"]))
                    L.append("")
                    if _dk:
                        _best = max(_dk, key=lambda r: r["acc"])
                        _txt = ("稠密在 H=4096 的最佳 acc 是 **%.3f**（lr=%g）；"
                                % (_best["acc"], _best["lr"]))
                        if _ev:
                            _ea = _ev[0]["acc"]
                            _txt += "事件臂是 **%.3f**（lr=%g）。" % (_ea, _ev[0]["lr"])
                            _gap = _best["acc"] - _ea
                            L += [_txt, "",
                                  ("**两臂精度相当（差 %+.3f）**，配合 %.1f%% 的墙钟优势，"
                                   "这个宽度上是干净的占优。" % (_gap, 100 * (_hi - 1)))
                                  if abs(_gap) <= 0.03 else
                                  ("**稠密更准 %+.3f**：所以 H=4096 是**权衡**（快 %.1f%%、精度低 %.3f），"
                                   "不是无条件占优。" % (_gap, 100 * (_hi - 1), -_gap))
                                  if _gap > 0 else
                                  ("**事件臂既更快又更准（acc %+.3f）**——但只有单 seed、单任务，"
                                   "要重复才能当作结论。" % (-_gap)),
                                  ""]
                        else:
                            L += [_txt, ""]
                elif _e1 and "acc_dense" in _e1:
                    L += ["**精度这一轴在 H=4096 上一次跑里是作废的**：那次测到",
                          "dense acc **%.3f**、事件臂 acc **%.3f**。" % (_e1["acc_dense"], _e1["acc_event"]),
                          "但 dense 在 H=4096 仍用为 H=1024 调的 lr=1e-4，**根本没学会**",
                          "（%.3f ≈ 随机基线 0.0625），而事件臂用 5e-4。" % _e1["acc_dense"],
                          "按本项目自己的纪律（对比前先把稠密臂 lr 调到能学会），",
                          "所以 **H=4096 目前只有墙钟结论，没有精度结论**。", ""]
'''
s = s[:i] + new + s[j:]
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§4c accuracy block is now data-driven")
