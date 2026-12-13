import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''                    if _dk:
                        _best = max(_dk, key=lambda r: r["acc"])'''
new = '''                    if _dk:
                        _best = max(_dk, key=lambda r: r["acc"])
                        # 事件臂的 acc 取自 ABBA 那次跑（同协议：seed 1、960 步、rng 1235）
                        if not _ev and _e1 and "acc_event" in _e1:
                            _ev = [{"arch": _e1.get("arm", "eventb"), "lr": 5e-4,
                                    "acc": _e1["acc_event"], "union": _e1["union_frac"]}]
                            L.append("（事件臂那一行取自 `results/timing_abba_eventb_h4096_seed1.json`——"
                                     "与上表同协议：seed 1、960 步、rng 1235。）")'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("4c now sources eventb acc from the ABBA run")
