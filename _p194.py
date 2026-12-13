import io
p = r"D:\OpenCode\config\memory\errors.md"
t = io.open(p, encoding="utf-8").read()
if "基线停在随机线" in t:
    print("already"); raise SystemExit
add = """
- 2026-12-13 | 生成器自动写出「事件臂既更快又更准（+0.258）」 | — | 稠密在 H=4096 停在随机线（0.043–0.0625），差值大是因为基线没训起来，不是对手更强 | 任何「A 比 B 准」的自动判定，必须先检查 B 是否越过随机基线；否则判「对比不成立」。已在 §4c 写死该前置条件 | 已验证
"""
io.open(p, "w", encoding="utf-8").write(t.rstrip() + add)
print("appended")
