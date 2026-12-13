"""篡改测试 v3：覆盖 §4 表格行（H=1024 的 0.816/0.719）与 §7 的表格单元。"""
import io, os, shutil, subprocess

WD = r"."
PY = r"python"
DOC = os.path.join(WD, "BRAINALG_RESULTS.md")
STAMP = os.path.join(WD, "results", "DOC_SHA256.json")

orig = io.open(DOC, encoding="utf-8").read()

# 自动找 §4 表里的两行
import re
m1 = re.search(r"\| H=1024 · eventx（ABBA） \| [^|]+ \| [0-9.]+ \| [0-9.]+ \| \*\*[0-9.]+\*\* \|", orig)
m2 = re.search(r"\| H=1024 · eventb（ABBA） \| [^|]+ \| [0-9.]+ \| [0-9.]+ \| \*\*[0-9.]+\*\* \|", orig)
print("找到 §4 行:", bool(m1), bool(m2))

CASES = {}
if m1:
    CASES["§4 表 H=1024 eventx 比值"] = (m1.group(0), m1.group(0).replace("**0.816**", "**0.900**"))
if m2:
    CASES["§4 表 H=1024 eventb 比值"] = (m2.group(0), m2.group(0).replace("**0.719**", "**0.850**"))
CASES["§7 判决行 0.816×"] = ("（0.816× / 0.719×）", "（0.900× / 0.719×）")

shutil.copy2(DOC, DOC + ".bak")
shutil.copy2(STAMP, STAMP + ".bak")
try:
    for name, (a, b) in CASES.items():
        if a not in orig:
            print("%-30s SKIP" % name)
            continue
        io.open(DOC, "w", encoding="utf-8").write(orig.replace(a, b, 1))
        subprocess.run([PY, "stamp_doc.py"], capture_output=True, cwd=WD,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        r = subprocess.run([PY, "verify_doc.py"], capture_output=True, cwd=WD,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        print("%-30s %s" % (name, "抓到" if r.returncode != 0 else "*** 漏网 ***"))
finally:
    shutil.move(DOC + ".bak", DOC)
    shutil.move(STAMP + ".bak", STAMP)
    r = subprocess.run([PY, "verify_doc.py"], capture_output=True, cwd=WD,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print("还原后:", r.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
