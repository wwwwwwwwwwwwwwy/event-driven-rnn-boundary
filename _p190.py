import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''          "3. **精度**：H=1024 上事件臂 0.288 vs 稠密 0.312（差 0.024）；**H=4096 的精度对比尚未建立**——稠密基线在该宽度/训练预算下没训起来（§4c）。",'''
new = '''          "3. **精度**：H=1024 上事件臂 0.288 vs 稠密 0.312（差 0.024）；%s" % _p3_4096,'''
assert old in s
s = s.replace(old, new, 1)

# 在 §0 判决块之前计算 _p3_4096
anchor = '''    L += ["## 0. 结论先行（数值来自 results/*.json；步数/参数量来自脚本与源码，已注明）", "",'''
assert anchor in s
calc = '''    _a4a = load("results/acc_h4096.json")
    _a4b = load("results/acc_h4096_probe.json")
    _a4all = (_a4a or []) + (_a4b or [])
    _d4 = [r for r in _a4all if r["arch"] == "dense"]
    _e4 = load("results/timing_abba_eventb_h4096_seed1.json")
    if _d4 and max(r["acc"] for r in _d4) > 0.15:
        _bd = max(_d4, key=lambda r: r["acc"])
        _ea = _e4["acc_event"] if _e4 else None
        if _ea is not None:
            _p3_4096 = ("H=4096 上稠密在 lr=%g 达到 **%.3f**，事件臂 %.3f（差 %+.3f）——**精度对比成立**（§4c）。"
                        % (_bd["lr"], _bd["acc"], _ea, _ea - _bd["acc"]))
        else:
            _p3_4096 = "H=4096 上稠密在 lr=%g 达到 **%.3f**（§4c）。" % (_bd["lr"], _bd["acc"])
    else:
        _p3_4096 = ("**H=4096 的精度对比尚未建立**——稠密基线在该宽度/训练预算下没训起来（§4c）。")

'''
s = s.replace(anchor, calc + anchor, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("§0 bullet 3 now data-driven")
