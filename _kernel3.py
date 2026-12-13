"""_kernel3.py —— 稀疏执行第三条路线：per-sample 块 gather（块内稠密）+ torch.compile

被测对象：循环写入的一个时间步 `u = h @ W.T`，B=64（与 runner.py 的 BATCH 一致），
CPU、torch 2.15.0+cpu、固定 2 线程（本机另有 6 线程训练队列在跑）。

实现（都只算这一行，不含 W_in / 阈值逻辑）：
  dense        u = h @ W.t()                                      MAC = B*H*H
  union-gather 并集行: u = h @ W[kidx].t()                        MAC = B*H*k
               —— 与 micro_event.py 同口径（列不裁剪），即已知 "3.5~6.5x" 那条的写法
  union-both   并集行列: u = h[:,kidx] @ W[kidx][:,kidx].t()      MAC = B*k*k
               —— models2.py EventRNN 第 227 行的实际写法
  scatter      按 (sample,unit) 对 scatter-add                    MAC = B*n_per*H
  block-gather 每样本把活跃行扩成 BLOCK=16 的块，行列都只在本样本活跃块里收缩，
               只产出这些行（要求算法只读活跃块内的 u）           MAC = B*|块扩行|*n_per
  block-cols   只按列取块、输出完整 (B,H)，可以直接替换模型那一行  MAC = B*|块扩列|*H

稀疏口径 mode：
  nominal       每样本放电率 p=U，并集 k=round(U*H)：所有实现的名义代价比例都等于 U
  union_matched 令 batch 并集 = U（p=1-(1-U)^(1/B)），看 per-sample 活性真很小时怎样
  blocked       每样本激活 round(U*H/16) 个**连续块**（结构化活跃），块扩后无浪费

编译：所有 compile 版用 torch.compile(dynamic=True)（一份图覆盖所有 H/U，避免每个 cell 重编）。
      block 两档编译内层块 kernel（整步 64 次 Python 循环的整图编译见 --whole-step，实测更慢）。
      无 MSVC cl.exe 时 inductor 直接报错，整表 compile 行记为 unavailable 并保留原文。

用法：
  THREADS=2 python _kernel3.py                # 主表
  THREADS=2 python _kernel3.py --whole-step   # 只补测"整步 loop 一起编译"，合并进同一 json
  （inductor 需要 cl.exe，先 call vcvars64.bat）
"""
import json
import os
import shutil
import sys
import time

import torch

B = 64
BLOCK = 16
HS = tuple(int(x) for x in os.environ.get("K3_HS", "256,512,1024").split(","))
US = tuple(float(x) for x in os.environ.get("K3_US", "0.05,0.10,0.20").split(","))
ROUNDS = 2          # 交错重复轮数（每轮把所有实现各测一遍，取各实现的最小值）
NO_COMPILE = {"col-mma"}   # 这一档只测 eager（compile 版对列跨步 gather 只会更慢，见 whole-step）
REPS = 2            # bench 内部重复次数
TARGET_MS = 30.0    # 单次测量目标时长
JSON_PATH = "results/kernel_bench.json"

torch.set_num_threads(int(os.environ.get("THREADS", "2")))
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass


# ---------------------------------------------------------------- timing
def _t(fn, n):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000.0


def bench(fn, reps=REPS):
    fn()
    t = _t(fn, 4)
    iters = max(6, min(150, int(TARGET_MS / max(t, 1e-4))))
    return min(_t(fn, iters) for _ in range(reps)), iters


# ---------------------------------------------------------------- data
def make_cell(H, U, mode, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(H, H, generator=g) * (1.2 / H ** 0.5)
    h0 = torch.randn(B, H, generator=g)
    k_union = max(1, int(round(U * H)))

    if mode == "nominal":
        p = U
        idxs = [torch.randperm(H, generator=g)[:max(1, int(round(p * H)))].sort().values
                for _ in range(B)]
    elif mode == "union_matched":
        p = 1.0 - (1.0 - U) ** (1.0 / B)
        idxs = [torch.randperm(H, generator=g)[:max(1, int(round(p * H)))].sort().values
                for _ in range(B)]
    elif mode == "blocked":
        nb = max(1, int(round(U * H / BLOCK)))
        idxs = []
        for _ in range(B):
            blk = torch.randperm(H // BLOCK, generator=g)[:nb].sort().values
            idxs.append((blk[:, None] * BLOCK + torch.arange(BLOCK)).ravel())
    else:
        raise ValueError(mode)

    kidx = torch.randperm(H, generator=g)[:k_union].sort().values
    hs = torch.zeros(B, H)
    for b, idx in enumerate(idxs):
        hs[b, idx] = h0[b, idx]
    hu = torch.zeros(B, H)
    hu[:, kidx] = h0[:, kidx]
    return {"W": W, "hs": hs, "hu": hu, "idxs": idxs, "kidx": kidx,
            "n_per": int(idxs[0].numel()), "k_union": k_union}


def block_idx(idxs, H, BS):
    """活跃单元 -> 块扩后的行/列索引（块内稠密）"""
    rows_l, cols_l, colblk_l = [], [], []
    for idx in idxs:
        blk = torch.unique(idx // BS)
        bc = (blk[:, None] * BS + torch.arange(BS)).ravel()
        rows_l.append(bc)
        cols_l.append(idx)
        colblk_l.append(bc)
    return rows_l, cols_l, colblk_l


# ---------------------------------------------------------------- compile
def compile_probe():
    info = {"torch": torch.__version__, "cl_on_path": shutil.which("cl") is not None,
            "probe_ok": False, "probe_error": None}

    def f(x):
        return x * 2 + 1

    try:
        torch.compile(f)(torch.randn(4, 4))
        info["probe_ok"] = True
    except Exception as e:
        info["probe_error"] = "%s: %s" % (type(e).__name__, str(e).strip())
    return info


@torch.compile(dynamic=True)
def _blk_kernel(hb, W, rows, cols):
    return hb.index_select(0, cols) @ W.index_select(0, rows).index_select(1, cols).t()


@torch.compile(dynamic=True)
def _blkc_kernel(hb, W, cb):
    return hb.index_select(0, cb) @ W.index_select(1, cb).t()


# ---------------------------------------------------------------- impls
def build_impls(cell, H):
    W, hs, hu = cell["W"], cell["hs"], cell["hu"]
    kidx, idxs = cell["kidx"], cell["idxs"]
    k, n_per = cell["k_union"], cell["n_per"]
    rows_l, cols_l, colblk_l = block_idx(idxs, H, BLOCK)

    b_idx = torch.arange(B).repeat_interleave(n_per)
    j_idx = torch.cat(idxs)
    hb = hs[b_idx, j_idx]
    Wt = W.t()

    def dense():
        return hs @ W.t()

    def union_gather():
        return hu @ W.index_select(0, kidx).t()

    def union_both():
        return hu.index_select(1, kidx) @ W.index_select(0, kidx).index_select(1, kidx).t()

    def col_mma():
        """models2.py EventRNN 第 227 行的形式：列受限、仍产出完整 (B,H)。
        u = h[:,idx] @ W[:,idx].t()  —— 代价 B*k*H，但 gather 的是 W 的列（跨步拷贝）。"""
        return hu.index_select(1, kidx) @ W.index_select(1, kidx).t()

    def scatter():
        cols = Wt.index_select(0, j_idx)
        u = torch.zeros(B, H)
        u.index_add_(0, b_idx, cols * hb.unsqueeze(1))
        return u

    def block_gather():
        u = torch.zeros(B, H)
        for b in range(B):
            rows = rows_l[b]
            u[b, rows] = hs[b].index_select(0, cols_l[b]) @ \
                W.index_select(0, rows).index_select(1, cols_l[b]).t()
        return u

    def block_cols():
        u = torch.zeros(B, H)
        for b in range(B):
            cb = colblk_l[b]
            u[b] = hs[b].index_select(0, cb) @ W.index_select(1, cb).t()
        return u

    def block_gather_c():
        u = torch.zeros(B, H)
        for b in range(B):
            rows = rows_l[b]
            u[b, rows] = _blk_kernel(hs[b], W, rows, cols_l[b])
        return u

    def block_cols_c():
        u = torch.zeros(B, H)
        for b in range(B):
            cb = colblk_l[b]
            u[b] = _blkc_kernel(hs[b], W, cb)
        return u

    bc = sum(r.numel() for r in rows_l) / B          # 块扩后的行/列数（每样本均值）
    macs = {"dense": B * H * H, "union-gather": B * H * k, "union-both": B * k * k,
            "col-mma": B * k * H,
            "scatter": (B * n_per) * H, "block-gather": int(B * bc * n_per),
            "block-cols": int(B * bc * H)}
    fns = {"dense": dense, "union-gather": union_gather, "union-both": union_both,
           "col-mma": col_mma,
           "scatter": scatter, "block-gather": block_gather, "block-cols": block_cols}
    compiled = {}
    for name, fn in (("dense", dense), ("union-gather", union_gather),
                     ("union-both", union_both), ("scatter", scatter)):
        compiled[name] = torch.compile(fn, dynamic=True)
    compiled["block-gather"] = block_gather_c
    compiled["block-cols"] = block_cols_c
    return fns, compiled, macs, bc


# ---------------------------------------------------------------- verify
def verify(H, cell, fns):
    with torch.no_grad():
        ref_s = cell["hs"] @ cell["W"].t()
        ref_u = cell["hu"] @ cell["W"].t()
        kidx = cell["kidx"]
        rows_l, _, _ = block_idx(cell["idxs"], H, BLOCK)
        out = {}
        for name in ("dense", "scatter", "block-cols"):
            out[name] = round(float((fns[name]() - ref_s).abs().max()), 8)
        for name in ("union-gather", "union-both"):
            out[name] = round(float((fns[name]() - ref_u[:, kidx]).abs().max()), 8)
        out["col-mma"] = round(float((fns["col-mma"]() - ref_u).abs().max()), 8)
        u = fns["block-gather"]()
        err = 0.0
        for b in range(B):
            r = rows_l[b]
            err = max(err, float((u[b, r] - ref_s[b, r]).abs().max()))
        out["block-gather"] = round(err, 8)
    return out


# ---------------------------------------------------------------- table
def rebase(tbl):
    """dense 的墙钟只取决于 H（与 U 无关），所以按 H 把所有 dense eager 采样的最小值
    作为统一基线；逐格基线（可能被后台负载抬高）另存为 speedup_cellwise。"""
    base = {}
    for r in tbl:
        if r.get("status") == "ok" and r["impl"] == "dense" and not r["compile"]:
            base[r["H"]] = min(base.get(r["H"], 1e9), r["ms"])
    for r in tbl:
        if r.get("status") != "ok":
            continue
        b = base[r["H"]]
        r["base_ms"] = round(b, 4)
        if r["impl"] == "dense" and not r["compile"]:
            r["speedup_cellwise"] = r["speedup"]
            r["speedup"] = 1.0
        else:
            r["speedup_cellwise"] = r["speedup"]
            r["speedup"] = round(b / r["ms"], 3)
    return {str(k): round(v, 4) for k, v in base.items()}


def print_table(tbl, title):
    print("\n--- %s ---" % title, flush=True)
    print("%5s %6s %5s %6s %14s %5s %10s %9s %9s %10s"
          % ("H", "U", "nper", "union", "impl", "cmp", "ms", "speedup", "mac比", "err"),
          flush=True)
    for r in tbl:
        if r.get("status") != "ok":
            print("%5d %6.2f %5d %6d %14s %5s %10s %9s %9s %10s"
                  % (r["H"], r["U"], r.get("n_per", 0), r.get("union_size", 0), r["impl"],
                     r["compile"], "ERR", "-", "-", str(r.get("error"))[:40]), flush=True)
            continue
        print("%5d %6.2f %5d %6d %14s %5s %10.4f %9.2f %9.4f %10.2e"
              % (r["H"], r["U"], r["n_per"], r["union_size"], r["impl"],
                 int(r["compile"]), r["ms"], r["speedup"], r["mac_ratio_vs_dense"],
                 r["max_abs_err"] if isinstance(r["max_abs_err"], float) else -1.0),
              flush=True)


def run_mode(mode, impl_list, with_compile, sink):
    print("  [%s] 采集中..." % mode, flush=True)
    for H in HS:
        for U in US:
            cell = make_cell(H, U, mode)
            fns, compiled, macs, bc = build_impls(cell, H)
            errs = verify(H, cell, fns)
            targets = [(n, False) for n in impl_list]
            if with_compile:
                targets += [(n, True) for n in impl_list if n not in NO_COMPILE]
            samples = {t: [] for t in targets}
            iters_used = {}
            dead = set()
            for _ in range(ROUNDS):                       # 交错轮，压掉后台负载抖动
                for name, is_c in targets:
                    if (name, is_c) in dead:
                        continue
                    fn = compiled[name] if is_c else fns[name]
                    try:
                        t_ms, it = bench(fn)
                        samples[(name, is_c)].append(t_ms)
                        iters_used[(name, is_c)] = it
                    except Exception as e:
                        dead.add((name, is_c))
                        samples[(name, is_c)] = ["ERR %s: %s"
                                                 % (type(e).__name__, str(e)[:600])]
                        print("    ! %s compile=%s FAILED: %s"
                              % (name, is_c, str(e).strip()[:200]), flush=True)
            base_ms = min(samples[("dense", False)])
            for (name, is_c), vals in samples.items():
                v0 = vals[0]
                if isinstance(v0, str):
                    row = {"H": H, "U": U, "mode": mode, "impl": name, "compile": is_c,
                           "status": "error", "error": v0, "macs": macs[name],
                           "mac_ratio_vs_dense": round(macs[name] / (B * H * H), 4),
                           "n_per": cell["n_per"], "union_size": cell["k_union"]}
                    sink.append(row)
                    continue
                ms = min(vals)
                sup = base_ms / ms
                row = {"H": H, "U": U, "mode": mode, "impl": name, "compile": is_c,
                       "status": "ok", "ms": round(ms, 4), "speedup": round(sup, 3),
                       "macs": macs[name],
                       "mac_ratio_vs_dense": round(macs[name] / (B * H * H), 4),
                       "n_per": cell["n_per"], "union_size": cell["k_union"],
                       "block_expanded_per_sample": round(bc, 2),
                       "max_abs_err": errs.get(name), "iters": iters_used.get((name, is_c)),
                       "compile_scope": ("whole-step" if (is_c and name in
                                          ("dense", "union-gather", "union-both", "scatter"))
                                         else ("inner-block-kernel" if is_c else None))}
                sink.append(row)
            print("    H=%4d U=%.2f done (dense %.4f ms)" % (H, U, base_ms), flush=True)


# ---------------------------------------------------------------- whole-step compile
def whole_step_probe(H=1024, U=0.10):
    """把整个 per-sample Python 循环一起交给 Dynamo（64 次迭代展开成一张图）。"""
    out = {}
    cell = make_cell(H, U, "nominal")
    W, hs = cell["W"], cell["hs"]
    rows_l, cols_l, colblk_l = block_idx(cell["idxs"], H, BLOCK)

    def step_rows():
        u = torch.zeros(B, H)
        for b in range(B):
            rows = rows_l[b]
            u[b, rows] = hs[b].index_select(0, cols_l[b]) @ \
                W.index_select(0, rows).index_select(1, cols_l[b]).t()
        return u

    def step_cols():
        u = torch.zeros(B, H)
        for b in range(B):
            cb = colblk_l[b]
            u[b] = hs[b].index_select(0, cb) @ W.index_select(1, cb).t()
        return u

    print("\n--- whole-step compile (H=%d U=%.2f, 64 次 Python 迭代整图) ---" % (H, U),
          flush=True)
    for name, fn in (("block-gather", step_rows), ("block-cols", step_cols)):
        t0 = time.perf_counter()
        try:
            c = torch.compile(fn, dynamic=True)
            c()
            sec = time.perf_counter() - t0
            ms_c, _ = bench(c)
            ms_e, _ = bench(fn)
            out[name] = {"compile_sec": round(sec, 1), "ms_compiled": round(ms_c, 4),
                         "ms_eager": round(ms_e, 4), "speedup": round(ms_e / ms_c, 3)}
            print("  %-12s compile %.1fs | compiled %.4f ms | eager %.4f ms | %.2fx"
                  % (name, sec, ms_c, ms_e, ms_e / ms_c), flush=True)
        except Exception as e:
            out[name] = {"error": "%s: %s" % (type(e).__name__, str(e).strip()[:900])}
            print("  %-12s FAIL %s" % (name, out[name]["error"][:300]), flush=True)
    return out


def attach(key, value):
    with open(JSON_PATH, encoding="utf-8") as f:
        d = json.load(f)
    d[key] = value
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    print("updated %s -> %s" % (JSON_PATH, key))


# ---------------------------------------------------------------- main
def main():
    if "--whole-step" in sys.argv:
        attach("whole_step_compile", whole_step_probe())
        print("WHOLE_STEP_OK")
        return

    probe = compile_probe()
    print("=== env ===")
    print("torch %s | threads %d | interop %d | B=%d | block=%d | cl_on_path=%s "
          "| compile_ok=%s"
          % (torch.__version__, torch.get_num_threads(), torch.get_num_interop_threads(),
             B, BLOCK, probe["cl_on_path"], probe["probe_ok"]), flush=True)
    if probe["probe_error"]:
        print("torch.compile UNAVAILABLE -> " + probe["probe_error"], flush=True)

    rows, um_rows, blk_rows = [], [], []
    main_impls = ("dense", "union-gather", "union-both", "col-mma", "scatter",
                  "block-gather", "block-cols")
    run_mode("nominal", main_impls, True, rows)
    base_n = rebase(rows)
    print("  统一 dense 基线 (ms)：%s" % base_n, flush=True)
    print_table(rows, "nominal（每样本 p=U，名义代价比例=U）")
    run_mode("union_matched", ("dense", "union-both", "col-mma", "scatter", "block-gather",
                               "block-cols"), False, um_rows)
    base_u = rebase(um_rows)
    print("  统一 dense 基线 (ms)：%s" % base_u, flush=True)
    print_table(um_rows, "union_matched（batch 并集=U，per-sample p=1-(1-U)^(1/64)）")
    run_mode("blocked", ("dense", "block-gather", "block-cols"), False, blk_rows)
    base_b = rebase(blk_rows)
    print("  统一 dense 基线 (ms)：%s" % base_b, flush=True)
    print_table(blk_rows, "blocked（每样本激活连续块，块扩无浪费）")

    def summarize(tbl, tag):
        cand = [r for r in tbl if r.get("status") == "ok"]
        good = sorted([r for r in cand if r["speedup"] > 1.05], key=lambda r: -r["speedup"])
        slow = [r for r in cand if r["speedup"] < 1.0]
        print("\n=== 判定：%s ===" % tag)
        print("  有效格 %d | >1.05x（真省）%d 格 | <1.0x（更慢）%d 格"
              % (len(cand), len(good), len(slow)))
        if good:
            print("  真省：")
            for r in good:
                print("    H=%4d U=%.2f %-13s compile=%-5s %6.2f×  ms=%.4f mac比=%.4f"
                      % (r["H"], r["U"], r["impl"], r["compile"], r["speedup"], r["ms"],
                         r["mac_ratio_vs_dense"]))
        else:
            print("  无")
        if slow:
            w = min(slow, key=lambda r: r["speedup"])
            print("  更慢：%d 格，最差 %.3f× (H=%d U=%.2f %s compile=%s)"
                  % (len(slow), w["speedup"], w["H"], w["U"], w["impl"], w["compile"]))
        else:
            print("  更慢：0 格")
        return good, slow

    g_n, s_n = summarize(rows, "nominal（每样本 p=U，名义代价比例=U）")
    g_u, s_u = summarize(um_rows, "union_matched（batch 并集=U）")
    g_b, s_b = summarize(blk_rows, "blocked（每样本激活连续块）")

    def slim(lst):
        return [{"H": r["H"], "U": r["U"], "impl": r["impl"], "compile": r["compile"],
                 "speedup": r["speedup"], "ms": r["ms"],
                 "mac_ratio": r["mac_ratio_vs_dense"]} for r in lst]

    out = {
        "note": "第三条路线：per-sample 块 gather(+torch.compile) vs dense / union-gather / "
                "scatter。全部只计循环写入一步 u = h @ W.T 的墙钟；B=64 与 runner.py 一致。",
        "config": {"B": B, "block": BLOCK, "H": list(HS), "U": list(US),
                   "rounds": ROUNDS, "reps_per_bench": REPS,
                   "target_ms_per_measure": TARGET_MS,
                   "threads": torch.get_num_threads(), "torch": torch.__version__,
                   "timing": "min(rounds of min(reps of per-iter mean))，各实现交错测量",
                   "compile": "torch.compile(dynamic=True)；dense/union/scatter 编译整步，"
                              "block 两档编译内层块 kernel"},
        "compile_env": probe,
        "dense_base_ms_by_H": {"nominal": base_n, "union_matched": base_u, "blocked": base_b},
        "table_nominal": rows,
        "table_union_matched": um_rows,
        "table_blocked": blk_rows,
        "montage": {
            "nominal_gt_1.05x": slim(g_n), "nominal_lt_1.0x_count": len(s_n),
            "union_matched_gt_1.05x": slim(g_u), "union_matched_lt_1.0x_count": len(s_u),
            "blocked_gt_1.05x": slim(g_b), "blocked_lt_1.0x_count": len(s_b),
        },
    }
    os.makedirs("results", exist_ok=True)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("\nwrote %s" % JSON_PATH)
    print("KERNEL3_OK")


if __name__ == "__main__":
    main()
