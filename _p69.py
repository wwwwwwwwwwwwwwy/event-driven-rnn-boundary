import io
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()
if "DOC_SHA256" in s: print("already"); raise SystemExit
anchor = '''    print("\\n%d passed, %d failed" % (len(PASS), len(FAIL)))'''
block = '''    # 文档哈希戳（防篡改：打戳后改动即失败）
    try:
        import hashlib, json as _json
        st_p = "results/DOC_SHA256.json"
        if os.path.exists(st_p):
            rec = _json.load(io.open(st_p, encoding="utf-8"))
            cur = hashlib.sha256(io.open(DOC, "rb").read()).hexdigest()
            ok = (rec["sha256"] == cur)
            (PASS if ok else FAIL).append("文档哈希与戳一致")
            print("%s  %-46s %s" % ("PASS" if ok else "FAIL",
                  "文档哈希与 results/DOC_SHA256.json 一致",
                  "sha256_16=%s" % cur[:16]))
        else:
            print("INFO  %-46s %s" % ("无哈希戳", "（先跑 stamp_doc.py）"))
    except Exception as e:
        FAIL.append("哈希检查失败: %r" % e)

'''
assert anchor in s
s = s.replace(anchor, block + anchor, 1)
io.open(p,"w",encoding="utf-8").write(s)
print("stamp check added to verify_doc")
