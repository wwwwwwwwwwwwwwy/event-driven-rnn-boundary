"""决定性对照：冻结阈值偏置（λ=0, bias.requires_grad=False）应当复现基线 0.160@2.15%。"""
import io, json, numpy as np, torch, torch.nn as nn
import models2, tasks2
torch.set_num_threads(2)
H, STEPS, LR, CLIP = 1024, 900, 5e-4, 1.0
task = tasks2.get("mqar4")
def train(freeze, seed):
    torch.manual_seed(seed)
    m,_ = models2.build("eventb@0.002", task.n_in, H)
    if freeze:
        m.bias.requires_grad_(False)
        m.bias.zero_()
    head = nn.Linear(H, task.n_classes)
    opt = torch.optim.Adam([p for p in list(m.parameters())+list(head.parameters()) if p.requires_grad], lr=LR)
    lossf=nn.CrossEntropyLoss(); rng=np.random.default_rng(7+seed)
    for step in range(1, STEPS+1):
        xb,yb=task.make_batch(64,rng)
        opt.zero_grad(set_to_none=True)
        o=m(xb); lg=head(torch.stack([o[t] for t in task.out_steps],1))
        loss=lossf(lg[:,0],yb[:,0]); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in opt.param_groups[0]["params"]], CLIP)
        opt.step()
    m.eval()
    with torch.no_grad():
        xe,ye=task.make_batch(256,np.random.default_rng(424242))
        oo=m(xe); acc=float((head(torch.stack([oo[t] for t in task.out_steps],1))[:,0].argmax(1)==ye[:,0]).float().mean())
    ex=m.extra()
    return {"freeze":freeze,"seed":seed,"acc":round(acc,4),
            "union":round(float(ex["union_frac"]),4),
            "bias_absmean":round(float(m.bias.abs().mean()),4)}
print("对照：eventx 0.160@2.2% | eventb λ=0（bias 可学）0.280@9.6%")
out=[]
for seed in range(3):
    r=train(True, seed); out.append(r)
    json.dump(out, io.open("results/bias_frozen.json","w",encoding="utf-8"), indent=1)
    print("  bias 冻结 seed%d acc %.3f  并集 %.1f%%  |bias| %.4f" % (seed,r["acc"],100*r["union"],r["bias_absmean"]), flush=True)
a=np.array([r["acc"] for r in out]); u=np.array([r["union"] for r in out])
print("\nbias 冻结 n=%d  acc %.3f±%.3f  并集 %.1f±%.1f%%" % (len(out),a.mean(),a.std(ddof=1),100*u.mean(),100*u.std(ddof=1)))
