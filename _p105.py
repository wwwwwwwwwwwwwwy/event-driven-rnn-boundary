import io
p = r"D:\OpenCode\config\memory\errors.md"
raw = io.open(p, "rb").read()
t = raw.decode("utf-8", errors="replace")
lines = t.splitlines()
bad_idx = [i for i, l in enumerate(lines) if "\ufffd" in l]
print("broken lines:", bad_idx, "of", len(lines))
for i in bad_idx:
    print("  before:", repr(lines[i][:80]))
clean_tail = ("2026-12-12 | python 脚本输出重定向到 PowerShell 管道/Out-File | 1 （UnicodeEncodeError GBK）+ 管道截断文本 | "
              "控制台 cp936 解码 UTF-8 的中文报错：让脚本自带 --out 直接写 UTF-8 文件，或 chcp 65001 + PYTHONIOENCODING=utf-8；"
              "读旧 GBK 内容用 errors=replace")
out = [l for l in lines if "\ufffd" not in l] + [clean_tail]
out += [
 "- 2026-12-13 | `gen_results.py --write` | 非0 | 格式串 TypeError 崩溃，文档未更新，但 `stamp_doc.py`/`verify_doc.py` 在**旧文件**上照样全过 → 误判为已更新 | 生成器跑完必须检查输出含 `[written]`；`verify_doc` 只证明「当前文件自洽」，不证明「文件是新的」 | 已验证",
 "- 2026-12-13 | 等价性测试比错类 | — | `eventx@` 实际构建的是 `EventFastRNN`，却拿 `EventRNN` 与 `EventBalRNN` 做前向/梯度等价比对，得出「完全等价」与训练差异矛盾 | 比对前先查 `build()` 的分支映射，别按命名猜类；作废的 5 个 run 已隔离到 results/pareto_buggy_eventb.json | 已验证",
]
io.open(p, "w", encoding="utf-8").write("\n".join(out) + "\n")
chk = io.open(p, encoding="utf-8").read()
print("rewrote OK | bytes:", len(chk.encode("utf-8")), "| replacement chars left:", chk.count("\ufffd"))
print("entries:", len(out))
