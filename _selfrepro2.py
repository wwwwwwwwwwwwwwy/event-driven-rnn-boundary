import io, hashlib, subprocess

PY = r"python"
WD = r"."
DOC = WD + r"\BRAINALG_RESULTS.md"

raw = open(DOC, "rb").read()
print("file bytes:", len(raw), "| CRLF count:", raw.count(b"\r\n"), "| LF count:", raw.count(b"\n"))

p = subprocess.run([PY, "gen_results.py"], capture_output=True, cwd=WD)
out = p.stdout
print("stdout bytes:", len(out), "| CRLF:", out.count(b"\r\n"))

# 去掉尾部装饰：一个空行 + "[dry-run] 加 --write 才写入" + 换行
suffix_variants = [
    b"\n\n[dry-run] \xe5\x8a\xa0 --write \xe6\x89\x8d\xe5\x86\x99\xe5\x85\xa5\n",
    b"\r\n\r\n[dry-run] \xe5\x8a\xa0 --write \xe6\x89\x8d\xe5\x86\x99\xe5\x85\xa5\r\n",
]
stripped = None
for suf in suffix_variants:
    if out.endswith(suf):
        stripped = out[: -len(suf)]
        print("stripped suffix,", len(out) - len(stripped), "bytes")
        break
if stripped is None:
    print("suffix not matched; tail =", out[-60:])

if stripped is not None:
    print("after strip:", len(stripped))
    print("byte-equal to file:", stripped == raw)
    print("sha strip:", hashlib.sha256(stripped).hexdigest()[:16])
    print("sha file :", hashlib.sha256(raw).hexdigest()[:16])
    if stripped != raw:
        # 找出第一个差异位置
        n = min(len(stripped), len(raw))
        i = next((k for k in range(n) if stripped[k] != raw[k]), None)
        print("first diff at", i)
        if i is not None:
            print("  gen  :", stripped[max(0, i - 60):i + 60])
            print("  file :", raw[max(0, i - 60):i + 60])
