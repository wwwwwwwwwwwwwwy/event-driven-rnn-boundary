"""H=1024 的最后一搏：torch.compile 能不能把二十多个逐元素算子融合掉。

成功判据：编译后的前向耗时要压到接近稠密（8.29 ms），否则这一档的负结果就是结构性的。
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

for H in (1024, 4096):
    rng = np.random.default_rng(0)
    x = t.make_batch(B, rng)[0]

    def timeit(fn, reps=30, warm=5):
        for _ in range(warm):
            fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t0) / reps * 1000

    torch.manual_seed(0)
    md, _ = models2.build("dense", t.n_in, H)
    md.train()
    with torch.no_grad():
        dense_ms = timeit(lambda: md(x))

    torch.manual_seed(0)
    m, _ = models2.build("eventh@0.002", t.n_in, H)
    m.train()
    ev_ms = timeit(lambda: m(x))

    rec = {"dense_ms": round(dense_ms, 2), "eventh_ms": round(ev_ms, 2),
           "ratio": round(dense_ms / ev_ms, 3), "compiled": None, "compile_ms": None,
           "note": ""}
    try:
        mc = torch.compile(m, mode="default", dynamic=False)
        t0 = time.perf_counter()
        y = mc(x)                       # 触发编译
        rec["compile_s"] = round(time.perf_counter() - t0, 1)
        cm = timeit(lambda: mc(x))
        rec["compiled"] = round(cm, 2)
        rec["compiled_ratio"] = round(dense_ms / cm, 3)
        print("H=%d  dense %.2f  eventh %.2f (%.3f)  compiled %.2f (%.3f)  编译 %.0fs"
              % (H, dense_ms, ev_ms, dense_ms / ev_ms, cm, dense_ms / cm, rec["compile_s"]))
    except Exception as e:
        rec["note"] = "%s: %s" % (type(e).__name__, str(e)[:200])
        print("H=%d  dense %.2f  eventh %.2f  compile FAILED: %s"
              % (H, dense_ms, ev_ms, rec["note"][:120]))
    out[str(H)] = rec

json.dump(out, io.open("results/compile_test.json", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("COMPILE_TEST_OK")
