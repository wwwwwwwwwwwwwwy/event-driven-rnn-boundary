import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
old = '''    text = "\\n".join(L)
    print(text)'''
new = '''    text = "\\n".join(L)
    # 护栏：普通字符串里误写 %% 会让文档出现字面 "%%"（本仓库犯过 6 次）。
    # 只有参与 % 格式化的字符串才需要 %%，生成后不该有任何残留。
    if "%%" in text:
        import re
        bad = [l for l in text.splitlines() if "%%" in l][:5]
        raise SystemExit("GEN_ABORT: 文档里残留字面 %%：\\n" + "\\n".join(bad))
    print(text)'''
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("guard added: any literal %% aborts generation")
