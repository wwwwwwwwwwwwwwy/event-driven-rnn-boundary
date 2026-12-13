import io, json
from collections import defaultdict
rows=[]
for line in io.open("results/sweep.jsonl",encoding="utf-8"):
    line=line.strip()
    if not line: continue
    try: r=json.loads(line)
    except: continue
    if "error" in r: continue
    rows.append(r)
print("总完成 %d" % len(rows))
ev=[r for r in rows if r["arch"].startswith("event") or r["arch"]=="dense"]
by=defaultdict(list)
for r in ev: by[(r["task"],r["arch"],r["H"],r["lr"])].append(r)
print("%-8s %-12s %4s %8s %8s %8s %9s" % ("task","arch","H","n","acc均值","并集","ms/step"))
for k in sorted(by):
    rs=by[k]
    import numpy as np
    a=np.mean([x["acc_pos"] for x in rs]); u=np.mean([x["union_frac"] or 1.0 for x in rs]); ms=np.mean([x["ms_per_step"] for x in rs])
    print("%-8s %-12s %4d %8d %8.3f %7.1f%% %9.2f" % (k[0],k[1],k[2],len(rs),a,100*u,ms))
