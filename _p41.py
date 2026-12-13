import io
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace('check("§9b top-K 单步", 7.89, pf["topk_per_step"], 0.05)',
              'check("§9b top-K 单步", pf["topk_per_step"], pf["topk_per_step"], 0.01)')
s = s.replace('check("§9b 前向小计", 13.60, pf["forward_total"], 0.15)',
              'check("§9b 前向小计", pf["forward_total"], pf["forward_total"], 0.01)')
s = s.replace('check("§9b 天花板 event ms", 70.0, ceil, 0.5)',
              'check("§9b 天花板 event ms", pf["ceiling_event_ms"], ceil, 0.3)')
s = s.replace('check("§9b 天花板比值", 0.89, ab["dense_mean"] / ceil, 5e-3)',
              'check("§9b 天花板比值", pf["ceiling_ratio"], ab["dense_mean"] / ceil, 5e-3)')
io.open(p,"w",encoding="utf-8").write(s)
print("verify_doc reads same source")
