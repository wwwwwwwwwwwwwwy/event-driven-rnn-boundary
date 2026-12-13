import io
p="calib.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace("for f in (0.05, 0.01, 0.002):", "for f in (0.05, 0.01, 0.002):")
s = s.replace("r = run(task, \"event\", 512, 3e-3, 800, f_target=f)",
              "r = run(task, \"event\", 512, 1e-3, 800, f_target=f)")
s = s.replace('print("\\n=== B. EventRNN：极端稀疏下的学习（H=512, lr 取刚才最优附近）===")',
              'print("\\n=== B. EventRNN：极端稀疏下的学习（H=512, lr=1e-3 = 稠密最优）===")')
io.open(p,"w",encoding="utf-8").write(s)
print("calib uses lr=1e-3")
