"""给当前文档打 SHA256 戳，供复核绑定版本；并在 verify_doc 里做防篡改检查。"""
import hashlib, io, json, os, time, sys

DOC = "BRAINALG_RESULTS.md"
p = "results/DOC_SHA256.json"

def sha(path):
    h = hashlib.sha256()
    h.update(io.open(path, "rb").read())
    return h.hexdigest()

cur = sha(DOC)
size = os.path.getsize(DOC)
if "--check" in sys.argv:
    if not os.path.exists(p):
        print("NO_STAMP")
        sys.exit(0)
    rec = json.load(io.open(p, encoding="utf-8"))
    ok = rec["sha256"] == cur and rec["bytes"] == size
    print("stamp  sha256_16=%s  bytes=%d" % (rec["sha256"][:16], rec["bytes"]))
    print("now    sha256_16=%s  bytes=%d" % (cur[:16], size))
    print("MATCH" if ok else "MISMATCH（文档在打戳后被改过）")
    sys.exit(0 if ok else 1)

json.dump({"sha256": cur, "sha256_16": cur[:16], "bytes": size,
           "stamped_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
          io.open(p, "w", encoding="utf-8"), indent=1)
print("stamped: sha256_16=%s  bytes=%d" % (cur[:16], size))
