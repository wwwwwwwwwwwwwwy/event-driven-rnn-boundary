import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''            if name == "block":
                m = _m3.BlockEventRNN(_n_in, H, G=8)'''
new = '''            if name.startswith("block"):
                m = _m3.BlockEventRNN(_n_in, H, G=8)'''
assert old in s
s = s.replace(old, new, 1)

# §4c 的参数量改成实算
old2 = '''        L += ["限制：本机 CPU、batch 64、单层循环；H=4096 的参数量是 16793600（不含读出层）。", ""]'''
new2 = '''        try:
            import models2 as _m2b
            _mt, _ = _m2b.build("dense", 97, 4096)
            _core = sum(p.numel() for p in _mt.parameters())
            _lim = ("限制：本机 CPU、batch 64、单层循环；H=4096 的参数量是 %d（不含读出层）"
                    " / %d（含读出层）。" % (_core, _core + 4096 * 16 + 16))
        except Exception:
            _lim = "限制：本机 CPU、batch 64、单层循环。"
        L += [_lim, ""]'''
assert old2 in s
s = s.replace(old2, new2, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("block param branch + 4c param computed")
