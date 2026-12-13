import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
bad = '    L += ["端到端耗时的大头是反向传播，而反向传播只要还在算 11 步的图，就不会因为前向稀疏而变小。", ""]"端到端耗时的大头是反向传播，而反向传播只要还在算 11 步的图，就不会因为前向稀疏而变小。", ""]'
good = '    L += ["端到端耗时的大头是反向传播，而反向传播只要还在算 11 步的图，就不会因为前向稀疏而变小。", ""]'
assert bad in s
s = s.replace(bad, good)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile
py_compile.compile(p, doraise=True)
print("syntax fixed + compiles")
