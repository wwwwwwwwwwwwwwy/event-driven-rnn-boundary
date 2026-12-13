import io
p = r"D:\OpenCode\config\memory\errors.md"
raw = io.open(p, "rb").read()
t = raw.decode("utf-8", errors="replace")
print("=== last 700 chars ===")
print(t[-700:])
print("=== replacement chars:", t.count("\ufffd"))
