import io, json
p="results/pareto_acc_union.json"
d=json.load(io.open(p,encoding="utf-8"))
keep=[r for r in d if r["arch"].startswith("eventx")]
drop=[r for r in d if not r["arch"].startswith("eventx")]
if drop:
    old=json.load(io.open("results/pareto_buggy_eventb.json",encoding="utf-8")) if __import__("os").path.exists("results/pareto_buggy_eventb.json") else []
    json.dump(old+drop, io.open("results/pareto_buggy_eventb.json","w",encoding="utf-8"), indent=1)
json.dump(keep, io.open(p,"w",encoding="utf-8"), indent=1)
print("最终保留 eventx %d 个（干净），隔离 %d 个（不可归因）" % (len(keep), len(drop)))
for r in keep:
    print("  %-14s seed%d acc %.3f union %.2f%%" % (r["arch"],r["seed"],r["acc"],100*r["union"]))
