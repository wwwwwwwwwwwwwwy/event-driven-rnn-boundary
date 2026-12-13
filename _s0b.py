import io
s=io.open("BRAINALG_RESULTS.md",encoding="utf-8").read()
i=s.find("## 0b. "); j=s.find("## 1. ")
print(s[i:j])
