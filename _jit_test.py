"""试 torch.jit.script 编 eventt。

§4l 只否证了 torch.compile（dynamo 要静态形状）。TorchScript 走另一条路，
它允许动态形状，所以 `nonzero` 不一定会失败。
先看能不能编、编出来数值是否一致、再谈速度。
"""
import io
import json
import time
import numpy as np
import torch

torch.set_num_threads(10)
torch.set_flush_denormal(True)

import models2, tasks2

H = 1024
B = 64
task = tasks2.get("mqar4")
torch.manual_seed(0)
m, _ = models2.build("eventt@0.002", task.n_in, H, record=False)
m.eval()
rng = np.random.default_rng(1234)
xb, _ = task.make_batch(B, rng)

with torch.no_grad():
    y_ref = m(xb)

print("eager forward ok, T=%d" % len(y_ref))

try:
    sm = torch.jit.script(m)
    print("jit.script OK")
except Exception as e:
    print("jit.script FAILED:")
    print(str(e)[:1500])
    raise SystemExit(0)

with torch.no_grad():
    y_jit = sm(xb)

print("分段数 eager=%d jit=%d" % (len(y_ref), len(y_jit)))
mx = max(float((a - b).abs().max()) for a, b in zip(y_ref, y_jit))
print("max|eager - jit| = %.3e" % mx)


def bench(fn, n=20):
    with torch.no_grad():
        for _ in range(3):
            fn(xb)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn(xb)
            ts.append((time.perf_counter() - t0) * 1000)
    v = np.array(ts)
    return float(np.median(v)), float(v.min())


me, mie = bench(m)
mj, mij = bench(sm)
print("eager  p50 %.2f ms  min %.2f" % (me, mie))
print("script p50 %.2f ms  min %.2f   -> 快 %.2f 倍" % (mj, mij, me / mj))

d = models2.build("dense", task.n_in, H)[0]
d.eval()
md, mid = bench(d)
print("dense  p50 %.2f ms  min %.2f   -> script/eager 对 dense 的比 %.3f / %.3f"
      % (md, mid, md / mj, md / me))

io.open("results/jit_script_eventt_h%d.json" % H, "w", encoding="utf-8").write(json.dumps(
    {"H": H, "batch": B, "threads": 10, "ok": True,
     "max_abs_diff": mx, "eager_ms": me, "script_ms": mj, "dense_ms": md,
     "eager_min": mie, "script_min": mij, "dense_min": mid},
    indent=1, ensure_ascii=False))
print("JIT_OK")
