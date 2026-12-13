import io
p="runner.py"; s=io.open(p,encoding="utf-8").read()

# 1) 可复现的 seed 派生
s = s.replace("import io\nimport json\nimport os\nimport time",
              "import io\nimport json\nimport os\nimport time\nimport zlib")
s = s.replace('rng = np.random.default_rng(1000 + 97 * j["seed"] + hash(j["key"]) % 1000)',
              'rng = np.random.default_rng(1000 + 97 * j["seed"] + zlib.crc32(j["key"].encode()) % 100000)')

# 2) 扩网格填满 24h
s = s.replace("H_LIST = [128, 256, 512]", "H_LIST = [128, 256, 512, 1024]")
s = s.replace("LR_LIST = [1e-3, 3e-3]", "LR_LIST = [5e-4, 1e-3, 3e-3]")
s = s.replace("SEEDS = [0, 1, 2]", "SEEDS = [0, 1, 2, 3, 4]")

# 3) 跳过内存/时间不可行的格
s = s.replace("""    jobs = []
""", """    jobs = []

    def feasible(task, arch, H):
        # delta 的快权重记忆是 (B,H,H)，H=1024 时会到几百 MB 且单步极慢
        if arch == "delta" and H > 512:
            return False
        # attn 的注意力是 (B,heads,T,T)，copy16 的 T=33 在 H=1024 下也可行，保留
        return True
""")
s = s.replace("""    def add(task, arch, H, lr, seed, prio):
        jobs.append""",
"""    def add(task, arch, H, lr, seed, prio):
        if not feasible(task, arch, H):
            return
        jobs.append""")
io.open(p,"w",encoding="utf-8").write(s)
print("runner patched: crc32 seed, wider grid, feasibility filter")
