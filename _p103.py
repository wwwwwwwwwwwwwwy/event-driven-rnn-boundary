import io
p = r"D:\OpenCode\config\memory\errors.md"
raw = io.open(p, "rb").read()
print("bytes:", len(raw), "BOM:", raw[:3])
for enc in ("utf-8", "gbk", "utf-8-sig"):
    try:
        t = raw.decode(enc)
        print("decodes as", enc, "| head:", repr(t[:60]))
    except Exception as e:
        print("fail", enc, str(e)[:60])
