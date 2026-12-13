import io
p = "gen_results.py"; s = io.open(p, encoding="utf-8").read()
for junk in ("        old = {512: (0.195 - 0.0, 4.85), 1024: (0.121, 1.36)}\n",
             "        a512 = [np.mean([r[\"acc\"] for r in rows[H]]) for H in sorted(rows)]\n",
             "        u1024 = [np.mean([r[\"union\"] for r in rows[H]]) for H in sorted(rows)]\n"):
    assert junk in s, junk[:40]
    s = s.replace(junk, "", 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("unused vars removed")
