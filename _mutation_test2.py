"""篡改测试 v2：这次专挑上一轮漏网的 0.816（文档里 6 处里的其余 5 处）。"""
import io, os, shutil, subprocess

WD = r"."
PY = r"python"
DOC = os.path.join(WD, "BRAINALG_RESULTS.md")
STAMP = os.path.join(WD, "results", "DOC_SHA256.json")

CASES = {
    "L38 主结论 0.816->0.900": ("dense/event = **0.816**", "dense/event = **0.900**"),
    "L46 表格单元 0.816->0.900": ("| 8.05 | 0.816 |", "| 8.05 | 0.900 |"),
    "L52 prose 0.816->0.900": ("从 0.816 掉到", "从 0.900 掉到"),
    "§4c 1.075->1.090": ("比值 **1.075**", "比值 **1.090**"),
    "§9c 41.87->46.87": ("（`step_cached`） | 41.87 |", "（`step_cached`） | 46.87 |"),
}

shutil.copy2(DOC, DOC + ".bak")
shutil.copy2(STAMP, STAMP + ".bak")
try:
    orig = io.open(DOC, encoding="utf-8").read()
    for name, (a, b) in CASES.items():
        if a not in orig:
            print("%-28s SKIP（找不到锚点）" % name)
            continue
        t = orig.replace(a, b, 1)
        io.open(DOC, "w", encoding="utf-8").write(t)
        subprocess.run([PY, "stamp_doc.py"], capture_output=True, cwd=WD,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        r = subprocess.run([PY, "verify_doc.py"], capture_output=True, cwd=WD,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        caught = r.returncode != 0
        print("%-28s %s" % (name, "抓到 (rc=1)" if caught else "*** 漏网 ***"))
finally:
    shutil.move(DOC + ".bak", DOC)
    shutil.move(STAMP + ".bak", STAMP)
    r = subprocess.run([PY, "verify_doc.py"], capture_output=True, cwd=WD,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    out = r.stdout.decode("utf-8", "replace").strip().splitlines()
    print("\n还原后:", out[-1] if out else "?")
