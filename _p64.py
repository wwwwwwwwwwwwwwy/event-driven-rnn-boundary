import io
p="gen_results.py"; s=io.open(p,encoding="utf-8").read()
anchor = '''    # ---- 8 复现'''
sec = '''    # ---- 9f 三条优化路径汇总
    tf = load("results/timing_abba_fused.json")
    if tf:
        a = tf["arms"]
        L += ["### 9f. 三条优化路径都试过，最好 0.938，仍 <1", "",
              "| 尝试 | 改动 | dense/该臂 | 并集 |", "|---|---|---|---|"]
        rows = [("evento", "amax 取索引（不构造 (B,H) 掩码）"),
                ("eventg", "门控限制到活跃列（一次广播乘替代两次 where）"),
                ("eventq", "自定义 `_SparseMM` 反向 + 5 步摊销阈值")]
        for key, desc in rows:
            src = a if key == "eventg" else None
            r = None
            if key in a and "ratio" in a[key]:
                r = a[key]["ratio"]
            if r is None:
                # evento/eventq 在前两次 ABBA 里
                other = load("results/timing_abba_kernel.json") if key in ("evento", "eventq") else None
                if other and key in other["arms"] and "ratio" in other["arms"][key]:
                    r = other["arms"][key]["ratio"]
            L.append("| %s | %s | %s | — |"
                     % (key, desc, "—" if not r else "**%.3f** [%.3f, %.3f]" % (r[0], r[1], r[2])))
        L += ["", "**三条路径都未过 1。** 它们的失败原因各不相同，且都被实测定位：", "",
              "1. **减算子**（evento）：只回收了约 1/4 的差距，因为剩下的开销在图上不在算子里；",
              "2. **限制门控到活跃列**（eventg）：反而更差——`index_copy` 的分散写比整张量广播乘更贵；",
              "3. **换反向**（eventq）：更差——反向本来就不是瓶颈（gather 的 fwd+bwd 比稠密快 2.4×），"
              "而摊销阈值会让并集从 11.8% 漂到 17.1%。", "",
              "**结论：在 PyTorch/CPU 上，逐单元事件驱动的墙钟结论是负的，且三次优化都救不回来。**",
              "§9c 的 1.42× 需要编译期融合（Triton/CUDA），本机无 GPU、无工具链，未实现。", ""]

'''
s = s.replace(anchor, sec + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("9f added")
