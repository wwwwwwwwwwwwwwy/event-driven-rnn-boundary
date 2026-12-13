import io, json
p="results/pareto_acc_union.json"
d=json.load(io.open(p,encoding="utf-8"))
keep=[r for r in d if r["arch"].startswith("eventx")]
drop=[r for r in d if not r["arch"].startswith("eventx")]
io.open("results/pareto_buggy_eventb.json","w",encoding="utf-8").write(
    json.dumps(drop,indent=1,ensure_ascii=False))
json.dump(keep, io.open(p,"w",encoding="utf-8"), indent=1)
print("保留 eventx %d 个，移到 pareto_buggy_eventb.json 的 eventb %d 个" % (len(keep), len(drop)))
for r in keep:
    print("  %-14s seed%d acc %.3f union %.2f%%" % (r["arch"],r["seed"],r["acc"],100*r["union"]))
