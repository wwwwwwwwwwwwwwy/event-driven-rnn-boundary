import io
s=io.open("BRAINALG_RESULTS.md",encoding="utf-8").read()
i=s.find("## 7. "); j=s.find("## 8. ")
print(s[i:j])
