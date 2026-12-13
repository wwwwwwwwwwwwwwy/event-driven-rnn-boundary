"""§4j 决定性判据：720 步的恶化是「权重状态」还是「进程状态」？

train:  训练 eventh，在 360 步与 1200 步各存一份权重（含 Adam 状态不需要）。
measure: **新进程**里加载两份权重，ABBA 交替测纯前向。
- 若 1200 步的权重明显更慢 -> 权重状态（可复现、可分析数值）
- 若两者一样快           -> 进程状态（不可复现，与训练步数绑定）
"""
import io, json, os, sys
import numpy as np, torch, torch.nn as nn
import models2, tasks2

H, BATCH = int(os.environ.get("H", "1024")), 64
NTH = int(os.environ.get("THREADS", "10"))
ARM = "eventh@0.002"
task = tasks2.get("mqar4")
torch.set_num_threads(NTH)
CKPT = "results/ckpt_eventh_%d.pt" % H
MARKS = (360, 1200)


def make():
    torch.manual_seed(0)
    m, _ = models2.build(ARM, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    return m, head


def train_phase():
    m, head = make()
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), lr=5e-4)
    lossf = nn.CrossEntropyLoss()
    rng = np.random.default_rng(1234)
    saved = {}
    for step in range(1, max(MARKS) + 1):
        xb, yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o = m(xb)
        lg = head(torch.stack([o[t] for t in task.out_steps], 1))
        lossf(lg[:, 0], yb[:, 0]).backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        if step in MARKS:
            saved[step] = {k: v.detach().clone() for k, v in m.state_dict().items()}
            saved["head_%d" % step] = {k: v.detach().clone() for k, v in head.state_dict().items()}
            import copy as _copy
            saved["opt_%d" % step] = _copy.deepcopy(opt.state_dict())
            print("  saved @%d" % step, flush=True)
    torch.save(saved, CKPT)
    print("CKPT_OK %s" % CKPT)


def measure_phase():
    try:
        saved = torch.load(CKPT, map_location="cpu", weights_only=False)
    except TypeError:
        saved = torch.load(CKPT, map_location="cpu")
    rng = np.random.default_rng(999)
    xs = [task.make_batch(BATCH, rng)[0] for _ in range(3)]
    res = {}
    arms = {}
    for tag in MARKS:
        m, head = make()
        m.load_state_dict(saved[tag])
        head.load_state_dict(saved["head_%d" % tag])
        m.eval()
        arms[tag] = m
    # warmup
    with torch.no_grad():
        for tag in MARKS:
            for x in xs:
                arms[tag](x)
    import time
    MODE = os.environ.get("MODE", "fwd")   # fwd | full
    blocks = {t: [] for t in MARKS}
    info = {t: [] for t in MARKS}
    lossf = nn.CrossEntropyLoss()
    rng_t = {t: np.random.default_rng(555) for t in MARKS}
    if MODE == "full":
        opt = {t: torch.optim.Adam(list(arms[t].parameters()), lr=5e-4) for t in MARKS}
        heads = {t: nn.Linear(H, task.n_classes) for t in MARKS}
        heads = {}
        for t in MARKS:
            hh = nn.Linear(H, task.n_classes)
            hh.load_state_dict(saved["head_%d" % t])
            heads[t] = hh
            opt[t] = torch.optim.Adam(list(arms[t].parameters()) + list(hh.parameters()), lr=5e-4)
            if os.environ.get("LOAD_OPT", "1") == "1" and "opt_%d" % t in saved:
                try:
                    opt[t].load_state_dict(saved["opt_%d" % t])
                    print("  loaded Adam state @%d" % t, flush=True)
                except Exception as _e:
                    print("  Adam state load failed @%d: %s" % (t, _e), flush=True)
        for t in MARKS:
            arms[t].train()
    for b in range(8):
        order = MARKS if b % 2 == 0 else MARKS[::-1]
        for tag in order:
            m = arms[tag]
            t0 = time.perf_counter()
            if MODE == "full":
                for _ in range(20):
                    xb, yb = task.make_batch(BATCH, rng_t[tag])
                    opt[tag].zero_grad(set_to_none=True)
                    o = m(xb)
                    lg = heads[tag](torch.stack([o[t] for t in task.out_steps], 1))
                    lossf(lg[:, 0], yb[:, 0]).backward()
                    torch.nn.utils.clip_grad_norm_(
                        list(m.parameters()) + list(heads[tag].parameters()), 1.0)
                    opt[tag].step()
                nstep = 20
            else:
                with torch.no_grad():
                    for i in range(40):
                        m(xs[i % 3])
                nstep = 40
            ms = (time.perf_counter() - t0) / nstep * 1000
            blocks[tag].append(ms)
            ex = m.extra()
            info[tag].append({"union": ex.get("union_frac"), "segments": ex.get("segments"),
                              "span": ex.get("span"), "gap": ex.get("gap"),
                              "absmin": ex.get("absmin"), "denorm": ex.get("denorm")})
    out = {"H": H, "threads": NTH, "arm": ARM,
           "blocks": {str(k): [round(v, 2) for v in vs] for k, vs in blocks.items()},
           "info": {str(k): v for k, v in info.items()}}
    for tag in MARKS:
        v = np.array(blocks[tag])
        out["mean_%d" % tag] = round(float(v.mean()), 2)
        out["cv_%d" % tag] = round(float(v.std(ddof=1) / v.mean()), 4)
        print("@%-5d %.2f ± %.2f ms  CV %.1f%%"
              % (tag, v.mean(), v.std(ddof=1), 100 * v.std(ddof=1) / v.mean()))
        import statistics as _st
        _u = [x["union"] for x in info[tag]]
        if _u and _u[0] is not None:
            print("        并集 %.2f%%  段数 %.0f  跨度 %.0f  间隔 %.2f  absmin %.1e"
                  % (100 * _st.mean(_u),
                     _st.mean([x["segments"] for x in info[tag]]),
                     _st.mean([x["span"] or 0 for x in info[tag]]),
                     _st.mean([x["gap"] or 0 for x in info[tag]]),
                     _st.mean([x["absmin"] or 0 for x in info[tag]])))
    r = out["mean_360"] / out["mean_1200"]
    print("ratio(360 / 1200) = %.3f  (>1 说明 1200 步的权重更慢)" % r)
    json.dump(out, io.open("results/weight_test_%s_%s_%d.json" % (os.environ.get("MODE", "fwd"), os.environ.get("LOAD_OPT", "1"), H), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("WEIGHT_TEST_OK")


if __name__ == "__main__":
    (train_phase if sys.argv[1] == "train" else measure_phase)()
