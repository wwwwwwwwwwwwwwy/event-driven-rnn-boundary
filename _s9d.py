import io
s=io.open("BRAINALG_RESULTS.md",encoding="utf-8").read()
i=s.find("### 9d."); j=s.find("## 10. ")
print(s[i:j])
