import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
fixes = [("### 5e. \u5899\u949f\uff1a\u5e76\u96c6 8.66%%", "### 5e. \u5899\u949f\uff1a\u5e76\u96c6 8.66%"),
         ("\u5e76\u96c6 100%% / 1.00\u00d7", "\u5e76\u96c6 100% / 1.00\u00d7")]
for a, b in fixes:
    assert a in s, a
    s = s.replace(a, b)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("two literal %% fixed")
