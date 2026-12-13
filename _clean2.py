import io
# 清掉之前无 STE 的 eventb 行，保留 eventx
p="results/pareto_acc_union.json"
import json
d=json.load(io.open(p,encoding="utf-8"))
keep=[r for r in d if r["arch"].startswith("eventx")]
drop=[r for r in d if not r["arch"].startswith("eventx")]
if drop:
    old=json.load(io.open("results/pareto_buggy_eventb.json",encoding="utf-8")) if __import__("os").path.exists("results/pareto_buggy_eventb.json") else []
    json.dump(old+drop, io.open("results/pareto_buggy_eventb.json","w",encoding="utf-8"), indent=1)
json.dump(keep, io.open(p,"w",encoding="utf-8"), indent=1)
print("保留 eventx %d，隔离 %d" % (len(keep), len(drop)))
