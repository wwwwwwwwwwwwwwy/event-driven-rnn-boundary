import io, re
src = io.open("models2.py", encoding="utf-8").read()

def extract(cls):
    i = src.find("class %s" % cls)
    j = src.find("\nclass ", i+10)
    body = src[i:j if j>0 else len(src)]
    k = body.find("    def forward(")
    m = body.find("\n    def ", k+10)
    return body[k:m if m>0 else len(body)]

a = extract("EventRNN")
b = extract("EventBalRNN")
print("=== EventRNN.forward（eventx，基线）===")
print(a)
print("\n=== EventBalRNN.forward（eventb，抗坍缩）===")
print(b)
