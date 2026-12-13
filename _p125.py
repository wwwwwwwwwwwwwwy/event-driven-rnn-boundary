import io
p = "_abba_b.py"; s = io.open(p, encoding="utf-8").read()
old = '''    d, e = np.array(blocks["dense"]), np.array(blocks[EVENT])'''
new = '''    # 精度：同一批权重、同一评测集，两臂都测
    accs = {}
    for name, (m, head, _opt) in arms.items():
        m.eval()
        with torch.no_grad():
            xe, ye = task.make_batch(256, np.random.default_rng(424242))
            oo = m(xe)
            lg = head(torch.stack([oo[t] for t in task.out_steps], 1))
            accs[name] = float((lg[:, 0].argmax(1) == ye[:, 0]).float().mean())
        m.train()

    d, e = np.array(blocks["dense"]), np.array(blocks[EVENT])'''
assert old in s
s = s.replace(old, new, 1)
old2 = '''           "arm": EVENT, "union_frac": u,'''
new2 = '''           "arm": EVENT, "union_frac": u,
           "acc_dense": round(accs["dense"], 4), "acc_event": round(accs[EVENT], 4),'''
assert old2 in s
s = s.replace(old2, new2, 1)
old3 = '''    print("wrote %s" % OUT)'''
new3 = '''    print("acc: dense %.3f | %s %.3f（960 步训练，未调 lr）" % (accs["dense"], EVENT, accs[EVENT]))
    print("wrote %s" % OUT)'''
assert old3 in s
s = s.replace(old3, new3, 1)
io.open(p, "w", encoding="utf-8").write(s)
import py_compile; py_compile.compile(p, doraise=True)
print("acc measurement added to _abba_b.py (for the confirmation run)")
