"""eventt：去掉所有 Python 标量提取之后，torch.compile 能不能融合？

对照：eventh（每步 4 次 .item()，compile 在 lo=float(...) 处 graph break）
"""
import io, json, os, time
import numpy as np
import torch
import models2, tasks2

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
torch.set_flush_denormal(True)
t = tasks2.get("mqar4")
B = 64
out = {}


def timeit(fn, reps=30, warm=5):
    for _ in range(warm):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000


for H in (1024, 4096):
    rng = np.random.default_rng(0)
    x = t.make_batch(B, rng)[0]
    rec = {}

    torch.manual_seed(0)
    md, _ = models2.build("dense", t.n_in, H)
    md.train()
    with torch.no_grad():
        rec["dense_ms"] = round(timeit(lambda: md(x)), 2)

    for arch in ("eventh@0.002", "eventt@0.002"):
        torch.manual_seed(0)
        m, _ = models2.build(arch, t.n_in, H)
        m.train()
        ev = timeit(lambda: m(x))
        key = arch.split("@")[0]
        rec[key + "_ms"] = round(ev, 2)
        rec[key + "_ratio"] = round(rec["dense_ms"] / ev, 3)
        try:
            mc = torch.compile(m, mode="default", dynamic=False)
            t0 = time.perf_counter()
            mc(x)
            rec[key + "_compile_s"] = round(time.perf_counter() - t0, 1)
            cm = timeit(lambda: mc(x))
            rec[key + "_compiled_ms"] = round(cm, 2)
            rec[key + "_compiled_ratio"] = round(rec["dense_ms"] / cm, 3)
            print("H=%d %-10s %.2f (%.3f)  compiled %.2f (%.3f)  编译 %.0fs"
                  % (H, key, ev, rec[key + "_ratio"], cm, rec[key + "_compiled_ratio"],
                     rec[key + "_compile_s"]), flush=True)
        except Exception as e:
            rec[key + "_err"] = "%s: %s" % (type(e).__name__, str(e)[:160])
            print("H=%d %-10s %.2f (%.3f)  compile FAILED %s"
                  % (H, key, ev, rec[key + "_ratio"], rec[key + "_err"][:90]), flush=True)
    out[str(H)] = rec

json.dump(out, io.open("results/eventt_compile.json", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("EVENTT_OK")
