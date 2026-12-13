"""篡改测试 v4：专挑上一轮漏网的点，验证 check_repro 是否兜住。"""
import io, os, re, shutil, subprocess

WD = r"."
PY = r"python"
DOC = os.path.join(WD, "BRAINALG_RESULTS.md")
STAMP = os.path.join(WD, "results", "DOC_SHA256.json")

orig = io.open(DOC, encoding="utf-8").read()

def find(pat):
    m = re.search(pat, orig)
    return m.group(0) if m else None

CASES = []

def add_case(name, anchor, repl):
    if anchor and anchor in orig:
        CASES.append((name, anchor, repl))

# 上一轮明确漏网的 4 类
add_case("§7 判决行 0.816×→0.817×", "（0.816× / 0.719×）", "（0.817× / 0.719×）")
add_case("§9c 41.87→41.88", "（`step_cached`） | 41.87 |", "（`step_cached`） | 41.88 |")
add_case("§0 判决3 0.288→0.295", "3 seeds）**0.288** vs 稠密 0.312", "3 seeds）**0.295** vs 稠密 0.312")
add_case("§4c 正文 1.075→1.076", "比值 **1.075**", "比值 **1.076**")
# 表体行（上一轮说完全不扫）
add_case("§0b 表体 1.088→1.090", "**1.088×**", "**1.090×**")
add_case("§0b 表体 66.13→67.13", "66.13 ± 5.88", "67.13 ± 5.88")
add_case("§4c H=2048 行 0.924→0.925", "**0.924** | [0.912, 0.938]", "**0.925** | [0.912, 0.938]")
add_case("§6 4096 行 17244176→17244177", "17244176", "17244177")
add_case("§4 ms 列 62.41→65.41", "62.41 ± 2.32", "65.41 ± 2.32")
# 硬编码常量洗白（0.816->0.880）
add_case("§0 L52 0.816→0.880", "从 0.816 掉到", "从 0.880 掉到")

shutil.copy2(DOC, DOC + ".bak")
shutil.copy2(STAMP, STAMP + ".bak")
try:
    caught = leaked = 0
    for name, a, b in CASES:
        io.open(DOC, "w", encoding="utf-8").write(orig.replace(a, b, 1))
        subprocess.run([PY, "stamp_doc.py"], capture_output=True, cwd=WD,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        r = subprocess.run([PY, "verify_doc.py"], capture_output=True, cwd=WD,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        ok = r.returncode != 0
        caught += ok
        leaked += (not ok)
        print("%-34s %s" % (name, "抓到" if ok else "*** 漏网 ***"))
    print("\n总计：抓到 %d / 漏网 %d" % (caught, leaked))
finally:
    shutil.move(DOC + ".bak", DOC)
    shutil.move(STAMP + ".bak", STAMP)
    r = subprocess.run([PY, "verify_doc.py"], capture_output=True, cwd=WD,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print("还原后:", r.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
