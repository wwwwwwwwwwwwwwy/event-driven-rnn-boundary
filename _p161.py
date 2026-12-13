import io
p = r"D:\OpenCode\config\memory\errors.md"
t = io.open(p, encoding="utf-8").read()
add = """
- 2026-12-13 | 文档里的参数量手打 | 0（核对全过） | §6 的 94736 与口径「不含读出层」矛盾、§4c 的 16793600 差 385024；`verify_doc` 只核 dense 一列，整列漏网 → 外部复审抓出 | 参数量一律 `build()` + `sum(p.numel())` 生成并写进口径；事件臂多出的 bias=H 要单列
- 2026-12-13 | 交给 verifier 时文档仍在重写 | — | 审计 10 分钟内文档被改 4 次、`DOC_SHA256.json` 跟着变，哈希戳形同版本号 | 先冻结（停 gen、打戳、不再改），再交审；报告首行写明绑定的 `sha256_16` 与字节数
"""
if "参数量手打" in t:
    print("already"); raise SystemExit
io.open(p, "w", encoding="utf-8").write(t.rstrip() + add)
print("appended 2 entries")
