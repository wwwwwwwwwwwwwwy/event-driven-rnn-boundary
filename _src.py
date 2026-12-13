import json, os
for p in ("results/pareto_h1024.json","results/union_measured.json","results/pareto_v1_controller_saturated.json"):
    if not os.path.exists(p): print(p,"不存在"); continue
    d=json.load(open(p))
    rows = d if isinstance(d,list) else d.get("rows",[])
    for r in rows:
        if r.get("arch","")=="eventx@0.001" or (r.get("kind")=="eventx" and abs(r.get("f_target",0)-0.001)<1e-9):
            print("%-45s H=%s union=%.4f acc=%s" % (p, r.get("H"), r.get("union",0), r.get("acc")))
