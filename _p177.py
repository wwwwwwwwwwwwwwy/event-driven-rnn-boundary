import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''                        else:
                            L += [_txt, ""]'''
new = '''                        else:
                            L += [_txt, ""]
                            if _best["acc"] < 0.15:
                                L += ["**也就是说：稠密在 H=4096 用这些 lr 都没学会**"
                                      "（最高 %.3f，随机基线 0.0625）。" % _best["acc"],
                                      "试过的 lr：%s。"
                                      % "、".join("%g" % r["lr"] for r in _dk),
                                      "所以 H=4096 的精度对比**目前不成立**——不是事件臂更准，"
                                      "而是稠密这条基线在这个宽度/预算下没训起来。", ""]'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("4c failure statement added")
