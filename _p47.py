import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
# 修正 §9b 的措辞：把"算术上不成立"改为"当前实现的上限"
s = s.replace('"**上界 %.3f < 1，仍然更慢。** 所以「再优化一下排序」这条路在算术上就不成立——"',
              '"**这是「当前实现」的上界 %.3f < 1。** 但它不等于架构上界，见 §9c——"')
anchor = '''    # ---- 8 复现'''
sec9c = '''    # ---- 9c 与实现无关的上界
    ce = load("results/ceiling_impl_independent.json")
    L += ["### 9c. 与实现无关的上界：1.42×，差距全在 kernel", "",
          "§9b 的 0.880 只是**当前 PyTorch 实现**的上限。要问「这个机制有没有前途」，",
          "必须问：把前向开销压到零，它能多快？", "",
          "关键事实：**事件臂的反向图与稠密完全相同**——同样的 11 步、同样的参数、",
          "同样要穿过整个计算图。所以任何实现最多只能把「前向」那部分按并集比例缩小。", ""]
    if ce:
        L += ["实测稠密在 H=1024 的耗时构成：", "",
              "| 项 | ms | 占比 |", "|---|---|---|",
              "| 完整一步 | %.2f | 100%% |" % ce["dense_full_ms"],
              "| 纯前向 | %.2f | %.1f%% |" % (ce["dense_forward_ms"], 100 * ce["dense_forward_ms"] / ce["dense_full_ms"]),
              "| 反向 + 优化器 | %.2f | **%.1f%%** |" % (ce["dense_backward_ms"], 100 * ce["backward_share"]), ""]
        L += ["于是「零前向开销」下的理想比值：", "",
              "| 并集 | 事件理想耗时 | dense/event 上限 |", "|---|---|---|"]
        for U in ("0.09", "0.05", "0.02", "0.01"):
            if U in ce["ceilings"]:
                ideal = ce["dense_backward_ms"] + ce["dense_forward_ms"] * float(U)
                L.append("| %.1f%% | %.2f ms | **%.3f×** |"
                         % (100 * float(U), ideal, ce["ceilings"][U]))
        L += ["", "**所以架构上限是 1.42×~1.47×，不是 0.880。** 差距（0.816 实测 vs 1.42 上限）"
              "全部来自 kernel 开销：top-K 排序、逐元素 mask 链、autograd 节点、gather。", "",
              "**结论修正**：这不是「机制没有前途」，而是「当前 PyTorch 实现吃掉了它」。",
              "要兑现 1.4×，需要 mask-aware 的自定义 kernel（前向只算活跃行、反向复用同一稀疏模式）。",
              "本文没有做这件事（本机无 GPU、无 CUDA 工具链），所以只能说：**上限 1.42× 存在，但未被实现。**", ""]

'''
s = s.replace(anchor, sec9c + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("9c added + 9b wording corrected")
