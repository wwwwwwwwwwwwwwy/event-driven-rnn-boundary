import io, re
s = io.open("verify_doc.py", encoding="utf-8").read()
print("check_doc 调用点:", len(re.findall(r"check_doc\(", s)) - 1)  # 减去定义
print("check_all_doc 调用点:", len(re.findall(r"check_all_doc\(", s)) - 1)
print("doc_text 读取点:", len(re.findall(r"doc_text\(\)", s)) - 1)
print("io.open(DOC) 读取点:", len(re.findall(r'io\.open\(DOC', s)))
