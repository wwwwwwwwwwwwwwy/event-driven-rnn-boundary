import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
for a, b in [
  ('"而这一格在受控条件下确实把并集从 3.7%% 打到 2.2%% 量级。", ""]',
   '"而这一格在受控条件下确实把并集从 3.7% 打到 2.2% 量级。", ""]'),
  ('"但并集从 2.2%% 到 9.9%% 的来源已经查清，见 §1c：",',
   '"但并集从 2.2% 到 9.9% 的来源已经查清，见 §1c：",'),
]:
    assert a in s, a[:40]
    s = s.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("two more fixed")
