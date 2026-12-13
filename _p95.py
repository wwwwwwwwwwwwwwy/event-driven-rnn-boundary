import io
p = "_abba_b.py"; s = io.open(p, encoding="utf-8").read()
old = "STEPS_PER_BLOCK, N_BLOCKS, H, BATCH = 120, 8, 1024, 64"
new = ("STEPS_PER_BLOCK = int(os.environ.get(\"STEPS_PER_BLOCK\", \"120\"))\n"
       "N_BLOCKS = int(os.environ.get(\"N_BLOCKS\", \"8\"))\n"
       "H = int(os.environ.get(\"H\", \"1024\"))\n"
       "BATCH = int(os.environ.get(\"BATCH\", \"64\"))")
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("H/BATCH/blocks now env-configurable")
