import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace('不能声称"显著更好"。", ""]', '不能声称「显著更好」。", ""]')
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("quote fixed + compiles")
