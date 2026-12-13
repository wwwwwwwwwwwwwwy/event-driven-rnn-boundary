import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
old = '''              "所以 §9c 的 1.42× 需要的不只是「少几个算子」，而是**把前向与反向的图都按稀疏模式重写**（自定义 kernel 或编译期融合），",
              "本机（无 GPU、无 CUDA 工具链）做不到。", ""]'''
new = '''              "所以 §9c 的 1.42× 需要的不只是「少几个算子」，而是**把前向与反向的图都按稀疏模式重写**。", ""]
    tk = load("results/timing_abba_kernel.json")
    if tk:
        a = tk["arms"]
        L += ["### 9e. 第二次尝试：自定义反向 + 摊销阈值，反而更差（0.776）", "",
              "实现 `EventQRNN`：", "",
              "1. `_SparseMM` 自定义 autograd Function —— 反向**只对活跃列**算 grad_W（`hk.t() @ g`），",
              "   绕开通用 `index_select` 反向会摊出完整 H×H 的问题；",
              "2. 阈值每 5 步算一次，中间按 `|u|` 均值**等比缩放**（解决「u 增长导致阈值失效」）；",
              "3. 仍用 `amax(0)` 取活跃单元。", "",
              "同一次 ABBA（6 块 × 100 步）：", "",
              "| 臂 | ms/step | dense/该臂 | 并集 |", "|---|---|---|---|"]
        for nm, lbl in (("dense", "dense"), ("evento", "evento（§9d 的 amax 版）"), ("eventq", "eventq（本次）")):
            if nm in a:
                r = a[nm].get("ratio")
                L.append("| %s | %.2f ± %.2f | %s | — |"
                         % (lbl, a[nm]["mean"], a[nm]["sd"],
                            "—" if not r else "**%.3f** [%.3f, %.3f]" % (r[0], r[1], r[2])))
        L += ["", "**自定义反向没有帮忙，反而更慢。** 两个原因都实测到了：", "",
              "1. **反向本来就不慢**：`h[:,idx] @ W[:,idx].t()` 的 fwd+bwd 比稠密快 **2.4×**（0.976 vs 2.386 ms），"
              "所以重写反向没有收益空间；",
              "2. **摊销阈值会漂移**：范数归一只能短期稳住，并集在 6 个块里从 11.8% 涨到 17.1%，计算量随之上升。", "",
              "**至此两条优化路径（减算子、换反向）都试过，最好只到 0.914。**", ""]'''
assert old in s
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("9e added")
