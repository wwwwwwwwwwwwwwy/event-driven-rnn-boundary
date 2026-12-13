"""篡改测试：把文档里的关键数字改掉，verify_doc 必须 FAIL；然后还原。"""
import io, os, shutil, subprocess

WD = r"."
PY = r"python"
DOC = os.path.join(WD, "BRAINALG_RESULTS.md")
STAMP = os.path.join(WD, "results", "DOC_SHA256.json")

shutil.copy2(DOC, DOC + ".bak")
shutil.copy2(STAMP, STAMP + ".bak")
try:
    t = io.open(DOC, encoding="utf-8").read()
    orig = t

    # 篡改 1：§0 的 0.816 -> 0.900（宽度序列里）
    t2 = t.replace("（0.534 / 0.618 / 0.719 / 0.816 / 0.924）",
                   "（0.534 / 0.618 / 0.719 / 0.900 / 0.924）", 1)
    # 篡改 2：§9c 的 41.87 -> 46.87
    t2 = t2.replace("| **不含数据生成的一步**（`step_cached`） | 41.87 |", "| **不含数据生成的一步**（`step_cached`） | 46.87 |", 1)
    # 篡改 3：§5e 的 0.288 -> 0.388
    t2 = t2.replace("| 0.2% | 0.288 |", "| 0.2% | 0.388 |", 1)
    assert t2 != t, "no mutation applied"
    io.open(DOC, "w", encoding="utf-8").write(t2)

    r = subprocess.run([PY, "stamp_doc.py"], capture_output=True, cwd=WD,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print("restamp:", r.stdout.decode("utf-8", "replace").strip())

    r = subprocess.run([PY, "verify_doc.py"], capture_output=True, cwd=WD,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    out = r.stdout.decode("utf-8", "replace")
    failed = [l for l in out.splitlines() if l.startswith("FAIL")]
    print("verify rc:", r.returncode, "| FAIL 行数:", len(failed))
    for l in failed[:8]:
        print("  ", l)
    print("\n篡改是否被抓到:", len(failed) > 0 and r.returncode != 0)
finally:
    shutil.move(DOC + ".bak", DOC)
    shutil.move(STAMP + ".bak", STAMP)
    r = subprocess.run([PY, "verify_doc.py"], capture_output=True, cwd=WD,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    out = r.stdout.decode("utf-8", "replace")
    print("\n还原后:", [l for l in out.splitlines() if "passed" in l][-1:], "rc:", r.returncode)
