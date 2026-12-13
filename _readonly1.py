import io
s = io.open("README.md", encoding="utf-8").read()
i = s.find("### 3. 两条路线的失败模式")
j = s.find("### 4.", i)
print(s[i:j][:1600])
