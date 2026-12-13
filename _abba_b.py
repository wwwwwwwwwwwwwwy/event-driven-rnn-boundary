"""ABBA 计时：dense vs eventb@0.002（STE + thr 不 detach + 可学 bias）。

与 timing_abba.py 唯一区别是 event 臂；协议完全相同，写入独立文件。
目的：9.6% 并集的配置是否真的比稠密快（§9c 的 1.42× 上界对应区间）。
"""
import io, json, os, time
import numpy as np, torch, torch.nn as nn
import models2, tasks2

STEPS_PER_BLOCK = int(os.environ.get("STEPS_PER_BLOCK", "120"))
N_BLOCKS = int(os.environ.get("N_BLOCKS", "8"))
H = int(os.environ.get("H", "1024"))
BATCH = int(os.environ.get("BATCH", "64"))
EVENT = os.environ.get("EVENT_ARM", "eventb@0.002")
OUT = os.environ.get("OUT_JSON", "results/timing_abba_eventb.json")

def build(arch, lr, task, seed=0):
    torch.manual_seed(seed)
    m, _ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=lr)
    return m, head, opt

def run_block(m, head, opt, task, rng, steps):
    lossf = nn.CrossEntropyLoss()
    t0 = time.perf_counter()
    for _ in range(steps):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
    return (time.perf_counter() - t0) / steps * 1000

def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    if os.environ.get("FTZ", "0") == "1":
        print("set_flush_denormal ->", torch.set_flush_denormal(True), flush=True)
    task = tasks2.get("mqar4")
    _seed = int(os.environ.get("SEED", "0"))
    arms = {"dense": build("dense", 1e-4, task, seed=_seed),
            EVENT: build(EVENT, 5e-4, task, seed=_seed)}
    rng = np.random.default_rng(1234 + _seed)
    for name, (m, head, opt) in arms.items():
        run_block(m, head, opt, task, rng, 20)
    m_ev = arms[EVENT][0]
    u = m_ev.extra()["union_frac"] if hasattr(m_ev, "extra") else 1.0
    print("warmup done | %s 并集 %.2f%%" % (EVENT, 100 * u), flush=True)
    order = ["dense", EVENT]
    blocks = {k: [] for k in order}
    per_block = {k: [] for k in order}
    for b in range(N_BLOCKS):
        for name in (order if b % 2 == 0 else order[::-1]):
            m, head, opt = arms[name]
            ms = run_block(m, head, opt, task, rng, STEPS_PER_BLOCK)
            blocks[name].append(ms)
            ex = m.extra() if hasattr(m, "extra") else {}
            per_block[name].append({"ms": round(ms, 2),
                                    "union": ex.get("union_frac"),
                                    "pair": ex.get("pair_rate")})
            print("[block %2d %-14s] %.2f ms/step  并集 %s 率 %s"
                  % (b, name, ms,
                     ("%.2f%%" % (100 * ex["union_frac"])) if ex.get("union_frac") else "—",
                     ("%.3f%%" % (100 * ex["pair_rate"])) if ex.get("pair_rate") else "—"),
                  flush=True)
    # 精度：同一批权重、同一评测集，两臂都测
    accs = {}
    for name, (m, head, _opt) in arms.items():
        m.eval()
        with torch.no_grad():
            xe, ye = task.make_batch(256, np.random.default_rng(424242))
            oo = m(xe)
            lg = head(torch.stack([oo[t] for t in task.out_steps], 1))
            accs[name] = float((lg[:, 0].argmax(1) == ye[:, 0]).float().mean())
        m.train()

    d, e = np.array(blocks["dense"]), np.array(blocks[EVENT])
    ratio = d / e
    rng2 = np.random.default_rng(0)
    bs = [ratio[rng2.integers(0, len(ratio), len(ratio))].mean() for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out = {"protocol": "same-process ABBA, %d blocks x %d steps, H=%d, batch=%d"
                      % (N_BLOCKS, STEPS_PER_BLOCK, H, BATCH),
           "arm": EVENT, "seed": _seed, "union_frac": u,
           "acc_dense": round(accs["dense"], 4), "acc_event": round(accs[EVENT], 4),
           "dense_ms": [round(float(x), 2) for x in d],
           "event_ms": [round(float(x), 2) for x in e],
           "ratio_mean": round(float(ratio.mean()), 3),
           "ratio_ci": [round(float(lo), 3), round(float(hi), 3)],
           "per_block_ratio": [round(float(x), 3) for x in ratio],
           "per_block": per_block,
           "ftz": os.environ.get("FTZ", "0") == "1"}
    io.open(OUT, "w", encoding="utf-8").write(json.dumps(out, indent=1))
    print("\ndense  %.2f ± %.2f ms/step" % (d.mean(), d.std(ddof=1)))
    print("%-14s %.2f ± %.2f ms/step" % (EVENT, e.mean(), e.std(ddof=1)))
    print("ratio dense/event = %.3f  [%.3f, %.3f]" % (ratio.mean(), lo, hi))
    print("每块比值: %s" % " ".join("%.2f" % x for x in ratio))
    verdict = ("CI 含 1：差值不显著" if lo <= 1 <= hi
               else ("CI 不含 1 且比值 > 1：event 更快"
                     if lo > 1 else
                     "CI 不含 1 且比值 < 1：event 更慢（负结果）"))
    print("  → %s" % verdict)
    print("acc: dense %.3f | %s %.3f（960 步训练，未调 lr）" % (accs["dense"], EVENT, accs[EVENT]))
    print("wrote %s" % OUT)
    print("TIMING_OK")

if __name__ == "__main__":
    main()
