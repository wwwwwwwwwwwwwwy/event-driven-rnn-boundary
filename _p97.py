import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''            L += ["**为什么慢**（前向分解）：选择（kthvalue）占完整前向的 %.0f%%；",
                  "把选择成本归零后，传播仍是稠密的 %.2f 倍。"
                  % (100 * (sc0["eventb_full"] - sc0["eventb_nosel"]) / sc0["eventb_full"],
                     sc0["eventb_nosel"] / sc0["dense"]),
                  "两个来源都是 O(BH) 量级，与稀疏度无关。", ""]'''
new = '''            _share = 100 * (sc0["eventb_full"] - sc0["eventb_nosel"]) / sc0["eventb_full"]
            _prop = sc0["eventb_nosel"] / sc0["dense"]
            L += ["**为什么慢**（前向分解）：选择（kthvalue）占完整前向的 %.0f%%，"
                  "把选择成本归零后传播仍是稠密的 %.2f 倍。" % (_share, _prop),
                  "两个来源都是 O(BH) 量级，与稀疏度无关。", ""]'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("format fixed")
