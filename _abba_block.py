"""ABBA 交错计时：dense vs models3 的 block / hybrid，H=1024。
独立验证 builder 自称的 1.9~2x，不采信自报。"""
import io, json, time, numpy as np, torch, torch.nn as nn
import models2, models3, tasks2
torch.set_num_threads(6)
H, BATCH, SPB, NB = 1024, 64, 100, 8
task = tasks2.get("mqar4")

def build(mod, arch, lr, seed=0):
    torch.manual_seed(seed)
    m = mod.build(arch, task.n_in, H) if mod is models3 else mod.build(arch, task.n_in, H)[0]
    if isinstance(m, tuple): m = m[0]
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam(list(m.parameters())+list(head.parameters()), lr=lr)
    return m, head, opt

def run_block(m, head, opt, rng, steps):
    lossf = nn.CrossEntropyLoss()
    t0=time.perf_counter()
    for _ in range(steps):
        xb,yb = task.make_batch(BATCH, rng)
        opt.zero_grad(set_to_none=True)
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        loss=lossf(lg[:,0], yb[:,0]); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(head.parameters()),1.0)
        opt.step()
    return (time.perf_counter()-t0)/steps*1000

arms = {
  "dense":  build(models2, "dense", 1e-4),
  "block32":build(models3, "block@32", 1e-4),
  "block8": build(models3, "block@8", 1e-4),
}
rng = np.random.default_rng(1234)
for k,(m,h,o) in arms.items(): run_block(m,h,o,rng,15)
print("warmup done\n", flush=True)
names = list(arms)
blocks = {k: [] for k in names}
for b in range(NB):
    seq = names if b % 2 == 0 else names[::-1]
    for nm in seq:
        m,h,o = arms[nm]
        ms = run_block(m,h,o,rng,SPB)
        blocks[nm].append(ms)
        print("[block %2d %-8s] %.2f ms/step" % (b, nm, ms), flush=True)
print()
res={"protocol":"ABBA %d blocks x %d steps H=%d B=%d" % (NB,SPB,H,BATCH)}
for nm in names:
    a=np.array(blocks[nm]); res[nm]={"ms":[round(float(x),2) for x in a],
                                     "mean":round(float(a.mean()),2),"sd":round(float(a.std(ddof=1)),2)}
    print("%-8s %.2f ± %.2f ms/step" % (nm, a.mean(), a.std(ddof=1)))
for nm in names[1:]:
    r=np.array(blocks["dense"])/np.array(blocks[nm])
    rng2=np.random.default_rng(0)
    bs=[r[rng2.integers(0,len(r),len(r))].mean() for _ in range(10000)]
    lo,hi=np.percentile(bs,[2.5,97.5])
    res[nm]["ratio_vs_dense"]=[round(float(r.mean()),4),round(float(lo),4),round(float(hi),4)]
    print("dense/%s = %.3f [%.3f, %.3f]  %s" % (nm, r.mean(), lo, hi,
          "更快" if lo>1 else ("更慢" if hi<1 else "无差别")))
io.open("results/timing_abba_block.json","w",encoding="utf-8").write(json.dumps(res,indent=1))
print("\nwrote results/timing_abba_block.json")
