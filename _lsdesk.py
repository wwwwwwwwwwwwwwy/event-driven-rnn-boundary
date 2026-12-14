import os
d = r"~\Desktop"
files = os.listdir(d)
print("total:", len(files))
for f in files:
    if "brainalg" in f or "进度" in f or f.endswith(".md"):
        print("  HIT:", repr(f))
print("--- 前 10 ---")
for f in files[:10]:
    print("  ", repr(f))
