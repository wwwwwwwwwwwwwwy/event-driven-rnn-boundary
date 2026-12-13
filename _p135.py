import io
p = "_abba_b.py"; s = io.open(p, encoding="utf-8").read()
old = '''    arms = {"dense": build("dense", 1e-4, task), EVENT: build(EVENT, 5e-4, task)}'''
new = '''    _seed = int(os.environ.get("SEED", "0"))
    arms = {"dense": build("dense", 1e-4, task, seed=_seed),
            EVENT: build(EVENT, 5e-4, task, seed=_seed)}'''
assert old in s
s = s.replace(old, new, 1)
old2 = '''    rng = np.random.default_rng(1234)'''
new2 = '''    rng = np.random.default_rng(1234 + _seed)'''
assert old2 in s
s = s.replace(old2, new2, 1)
old3 = '''           "arm": EVENT, "union_frac": u,'''
new3 = '''           "arm": EVENT, "seed": _seed, "union_frac": u,'''
assert old3 in s
s = s.replace(old3, new3, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("SEED env support added to _abba_b.py")
