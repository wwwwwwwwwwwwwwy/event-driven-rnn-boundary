import io
src = io.open("models2.py", encoding="utf-8").read()
def cls_body(name):
    i = src.find("class %s" % name)
    j = src.find("\nclass ", i + 10)
    return src[i:j if j > 0 else len(src)]
print("############ EventFastRNN (eventx) ############")
print(cls_body("EventFastRNN"))
