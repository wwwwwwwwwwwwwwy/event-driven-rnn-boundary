import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace('"## 10. 决策记录：为什么不去修放电坍缩"', '"## 9. 决策记录：为什么不去修放电坍缩"')
s = s.replace('"## 9. 复现"', '"## 10. 复现"')
io.open(p,"w",encoding="utf-8").write(s)
print("renumbered 9=决策 10=复现")
