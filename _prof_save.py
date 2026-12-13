import io, json, time, torch
torch.set_num_threads(6)
def timeit(fn, n=40, warm=8):
    for _ in range(warm): fn()
    t0=time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter()-t0)/n*1000
B,H,T=64,1024,11
u=torch.randn(B,H); W=torch.randn(H,H); h=torch.randn(B,H)
K=max(1,int(round(0.002*B*H))); idx=torch.arange(int(0.09*H))
vals={
 "topk_per_step": round(timeit(lambda: u.abs().flatten().kthvalue(B*H-K+1)),4),
 "matmul_per_step": round(timeit(lambda: h[:,idx]@W[:,idx].t()),4),
 "where_tanh_per_step": round(timeit(lambda: torch.where(u.abs()>=0.5, torch.tanh(u), h*0.9)),4),
 "sigmoid_per_step": round(timeit(lambda: torch.sigmoid((u.abs()-0.5)/0.1)),4),
 "T":T,"H":H,"B":B,"union":0.09,
}
vals["forward_total"]=round((vals["topk_per_step"]+vals["matmul_per_step"]
   +vals["where_tanh_per_step"]+vals["sigmoid_per_step"])*T,3)
ab=json.load(open("results/timing_abba.json"))
vals["event_ms"]=ab["event_mean"]; vals["dense_ms"]=ab["dense_mean"]
vals["backward_est"]=round(ab["event_mean"]-vals["forward_total"],2)
vals["ceiling_event_ms"]=round(ab["event_mean"]-vals["topk_per_step"]*T*0.9,2)
vals["ceiling_ratio"]=round(vals["dense_ms"]/vals["ceiling_event_ms"],4)
json.dump(vals, open("results/profile_h1024.json","w"), indent=1)
print("forward_total %.2f  backward_est %.2f" % (vals["forward_total"], vals["backward_est"]))
print("天花板: event %.2f ms  ratio %.4f" % (vals["ceiling_event_ms"], vals["ceiling_ratio"]))
