"""修版：阈值偏置单独参数组（lr=1e-5），重跑 acc-vs-并集。保留已完成的 eventx@0.002。"""
import io, json, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(6)
H, STEPS, LR, BIAS_LR = 1024, 900, 5e-4, 1e-5
task = tasks2.get("mqar4")
PATH = "results/pareto_acc_union.json"

def train(arch, lam, seed):
    torch.manual_seed(seed)
    m,_ = models2.build(arch, task.n_in, H)
    head = nn.Linear(H, task.n_classes)
    groups = [{"params": [p for n,p in m.named_parameters() if n!="bias"] + list(head.parameters()), "lr": LR}]
    if hasattr(m, "bias"):
        groups.append({"params": [m.bias], "lr": BIAS_LR})   # 偏置单独极小学率
    opt = torch.optim.Adam(groups)
    lossf = nn.CrossEntropyLoss(); rng = np.random.default_rng(7+seed)
    for step in range(1, STEPS+1):
        xb,yb = task.make_batch(64, rng)
        opt.zero_grad(set_to_none=True)
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        loss = lossf(lg[:,0], yb[:,0])
        if lam > 0 and getattr(m,"soft_rate",None) is not None:
            sr = m.soft_rate
            loss = loss + lam*((sr-sr.mean())**2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],1.0)
        opt.step()
    m.eval()
    with torch.no_grad():
        xe,ye=task.make_batch(256,np.random.default_rng(424242))
        oo=m(xe); acc=float((head(torch.stack([oo[t] for t in task.out_steps],1))[:,0].argmax(1)==ye[:,0]).float().mean())
    ex=m.extra()
    bias_norm = float(m.bias.abs().mean()) if hasattr(m,"bias") else 0.0
    return {"arch":arch,"lam":lam,"seed":seed,"acc":round(acc,4),
            "union":round(float(ex["union_frac"]),4),"bias_absmean":round(bias_norm,4)}

out = json.load(open(PATH)) if __import__("os").path.exists(PATH) else []
have = {(r["arch"], r["seed"]) for r in out}
print("已有 %d 个 run，开始补齐（偏置 lr=%g）" % (len(out), BIAS_LR))
plan = []
for f in (0.002, 0.005, 0.01):
    plan.append(("eventx@%g"%f, 0.0))
    plan.append(("eventb@%g"%f, 1.0))
for arch, lam in plan:
    for seed in range(3):
        if (arch, seed) in have:
            continue
        r = train(arch, lam, seed); out.append(r)
        json.dump(out, io.open(PATH,"w",encoding="utf-8"), indent=1)
        print("  %-14s seed%d  acc %.3f  并集 %5.1f%%  |bias| %.4f"
              % (arch, seed, r["acc"], 100*r["union"], r["bias_absmean"]), flush=True)
print("\n=== 汇总 ===")
for f in (0.002,0.005,0.01):
    for k in ("eventx","eventb"):
        rs=[r for r in out if r["arch"]=="%s@%g"%(k,f)]
        if rs:
            print("  %-8s f=%-6g n=%d acc %.3f  并集 %5.1f%%"
                  % (k,f,len(rs),np.mean([r["acc"] for r in rs]),100*np.mean([r["union"] for r in rs])))
