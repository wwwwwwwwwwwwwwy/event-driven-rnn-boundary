"""微基准：eventh 每步的固定开销落在哪几个算子上（B=64, H=1024/4096）。"""
import os, time
import numpy as np, torch

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
B, BINS = 64, 64
REP = 200


def bench(fn, rep=REP):
    for _ in range(20):
        fn()
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    return (time.perf_counter() - t0) / rep * 1000


for H in (1024, 4096):
    a = torch.rand(B, H).abs()
    flat = a.flatten()
    edges = torch.linspace(0.0, float(flat.max()), BINS + 1)
    b = torch.bucketize(flat, edges)
    idx = torch.nonzero(torch.rand(H) < 0.06, as_tuple=False).flatten()
    W = torch.randn(H, H)
    h = torch.randn(B, H)

    rows = [
        ("abs()", lambda: a.abs()),
        ("min+max (.item)", lambda: (float(flat.min()), float(flat.max()))),
        ("linspace(65)", lambda: torch.linspace(0.0, 1.0, BINS + 1)),
        ("bucketize", lambda: torch.bucketize(flat, edges)),
        ("bincount", lambda: torch.bincount(b, minlength=BINS + 2)),
        ("cumsum(65)", lambda: torch.cumsum(torch.bincount(b, minlength=BINS + 2), 0)),
        ("sigmoid(B,H)", lambda: torch.sigmoid(a - 0.5)),
        ("nonzero(H)", lambda: torch.nonzero(torch.rand(H) < 0.06, as_tuple=False)),
        ("h[:, idx]", lambda: h[:, idx]),
        ("W[:, idx]", lambda: W[:, idx]),
        ("(B,k)@(k,H)", lambda: h[:, idx] @ W[:, idx].t()),
        ("dense (B,H)@(H,H)", lambda: h @ W.t()),
    ]
    print("=" * 62)
    print("H=%d  B=%d  bins=%d  k=%d" % (H, B, BINS, idx.numel()))
    for name, fn in rows:
        try:
            print("  %-20s %8.3f ms" % (name, bench(fn)))
        except Exception as e:
            print("  %-20s ERR %s" % (name, e))
print("MICRO_OK")
