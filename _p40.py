import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
old_start = '''          "### 9b. 天花板计算：即使把排序完全免费，也翻不过来", "",'''
old_end = '''"端到端耗时的大头是反向传播，而反向传播只要还在算 11 步的图，就不会因为前向稀疏而变小。", ""]'''
i=s.find(old_start); j=s.find(old_end)
assert 0<=i<j
new = '''          "### 9b. 天花板计算：即使把排序完全免费，也翻不过来", "",
          "有人会提出：把 top-K 换成无排序的近似分位。这在 H=1024 上能省多少？",
          "实测拆解（隔离测量，单步；数据在 `results/profile_h1024.json`）：", ""]
    pf = load("results/profile_h1024.json")
    if pf:
        L += ["| 项 | ms/step | 可优化 |", "|---|---|---|",
              "| top-K 排序 | %.2f | ✅ 可摊薄 |" % pf["topk_per_step"],
              "| matmul + gather | %.2f | ❌ 已经是最小 |" % pf["matmul_per_step"],
              "| where + tanh | %.2f | ❌ 必需 |" % pf["where_tanh_per_step"],
              "| sigmoid | %.2f | ❌ 必需 |" % pf["sigmoid_per_step"],
              "| **前向小计（×%d 步）** | **%.2f** | |" % (pf["T"], pf["forward_total"]),
              "| 反向 + autograd | **%.2f** | ❌ 动不了 |" % pf["backward_est"], ""]
        L += ["即使把 top-K 的开销削减 90%%（摊到每 10 步算一次）：", "",
              "```",
              "%.2f − %.2f = %.2f ms   vs   dense %.2f ms   →   比值上限 %.3f"
              % (pf["event_ms"], pf["topk_per_step"] * pf["T"] * 0.9,
                 pf["ceiling_event_ms"], pf["dense_ms"], pf["ceiling_ratio"]),
              "```", "",
              "**上界 %.3f < 1，仍然更慢。** 所以「再优化一下排序」这条路在算术上就不成立——"
              % pf["ceiling_ratio"]]
    L += ["端到端耗时的大头是反向传播，而反向传播只要还在算 11 步的图，就不会因为前向稀疏而变小。", ""]'''
s = s[:i] + new + s[j:]
io.open(p,"w",encoding="utf-8").write(s)
print("9b now reads from profile JSON")
