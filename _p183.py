import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''                        if _ev:
                            _ea = _ev[0]["acc"]
                            _txt += "事件臂是 **%.3f**（lr=%g）。" % (_ea, _ev[0]["lr"])
                            _gap = _best["acc"] - _ea'''
new = '''                        if _ev and _best["acc"] < 0.15:
                            _ea = _ev[0]["acc"]
                            L += [_txt + "事件臂是 **%.3f**（lr=%g）。" % (_ea, _ev[0]["lr"]), "",
                                  "**稠密停在 %.3f ≈ 随机基线 0.0625，所以这不是「事件臂更准」，"
                                  "而是稠密这条基线在该宽度/预算下没训起来。**" % _best["acc"],
                                  "**H=4096 的精度对比据此判定为不成立**——只能报墙钟，不能报「更快且同样准」。", ""]
                        elif _ev:
                            _ea = _ev[0]["acc"]
                            _txt += "事件臂是 **%.3f**（lr=%g）。" % (_ea, _ev[0]["lr"])
                            _gap = _best["acc"] - _ea'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("accuracy verdict fixed: baseline-not-trained is not superiority")
