import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''                                L += ["**这不是「宽度一大就训不动」的普遍现象**：同一协议（seed 1、960 步、rng 1235）",
                                      "下，稠密在 **H=2048 的 acc 是 %.3f**（lr=%g）——学得会。" % (_t2048, _a2048[0]["lr"]),
                                      "所以失败是 **H=4096 特有**，在 lr∈{1e-4, 3e-4, 5e-4} 上都没出现。", ""]'''
new = '''                                _lrs = [r["lr"] for r in _dk]
                                if _e1 and "acc_dense" in _e1:
                                    _lrs = [1e-4] + _lrs
                                L += ["**这不是「宽度一大就训不动」的普遍现象**：同一协议（seed 1、960 步、rng 1235）",
                                      "下，稠密在 **H=2048 的 acc 是 %.3f**（lr=%g）——学得会。" % (_t2048, _a2048[0]["lr"]),
                                      "所以失败是 **H=4096 特有**：lr∈{%s} 全部停在机会线。"
                                      % "、".join("%g" % x for x in sorted(set(_lrs))), ""]'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("lr list dynamic")
