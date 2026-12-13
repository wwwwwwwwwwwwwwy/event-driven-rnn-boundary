import io
src = io.open("models2.py", encoding="utf-8").read()

def cls_body(name):
    i = src.find("class %s" % name)
    j = src.find("\nclass ", i + 10)
    return src[i:j if j > 0 else len(src)]

for name in ("EventRNN", "EventBalRNN"):
    body = cls_body(name)
    print("=" * 70)
    print(body[:body.find("    def forward")])
    k = body.find("    def extra")
    print("-" * 30, "extra()", "-" * 30)
    print(body[k:] if k > 0 else "  (no extra method)")
