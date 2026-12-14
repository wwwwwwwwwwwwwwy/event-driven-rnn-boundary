import io
import tasks2
names = [n for n in dir(tasks2) if not n.startswith("_")]
print("模块级名字:", [n for n in names if not callable(getattr(tasks2, n))])
# 常见做法：tasks2 里有个 dict 或者 get()
try:
    print("TASKS keys:", sorted(tasks2.TASKS.keys()))
except Exception as e:
    print("no TASKS:", e)
for cand in ("mqar4", "copy8", "assoc", "associative", "recall", "deltas", "parity", "sort"):
    try:
        t = tasks2.get(cand)
        print("%-12s n_in=%-4d n_classes=%-3d out_steps=%s" % (cand, t.n_in, t.n_classes, list(t.out_steps)))
    except Exception as e:
        print("%-12s -> %s" % (cand, type(e).__name__))
