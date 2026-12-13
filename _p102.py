import io, datetime
p = r"D:\OpenCode\config\memory\errors.md"
s = io.open(p, encoding="utf-8").read()
add = """
- 2026-12-13 | `gen_results.py --write` | 非0 | 格式串 TypeError 崩溃，文档未更新，但随后 `stamp_doc.py`/`verify_doc.py` 在**旧文件**上照样全过 → 误判为已更新 | 生成器跑完必须检查输出含 `[written]`；`verify_doc` 只证明"当前文件自洽"，不证明"文件是新的" | ✅ 已验证
- 2026-12-13 | 等价性测试比错类 | — | `eventx@` 实际构建的是 `EventFastRNN`，却拿 `EventRNN` 与 `EventBalRNN` 做前向/梯度等价比对，得出"完全等价"与训练差异矛盾 | 比对前先查 `build()` 的分支映射，别按命名猜类；作废的 5 个 run 已隔离 | ✅ 已验证
"""
if "gen_results.py --write" in s:
    print("already recorded"); raise SystemExit
s = s.rstrip() + "\n" + add
io.open(p, "w", encoding="utf-8").write(s)
print("appended 2 entries; file bytes:", len(s.encode("utf-8")))
