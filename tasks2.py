"""任务库：统一接口，支持多输出步。

每个任务提供：
    n_in, n_classes, seq_len, out_steps (tuple of t), n_out
    make_batch(n, rng) -> (x (n,T,n_in), y (n,n_out) int64)
读出方式统一：在 out_steps 这些时刻取 hidden，过同一个 Linear(H, n_classes)。
"""
import numpy as np
import torch


class MQAR:
    """多查询联想回忆。n_pairs 个 (key,value)，问 n_queries 个 key。"""
    name = "mqar"

    def __init__(self, n_keys=32, n_vals=16, n_pairs=4, n_queries=2):
        self.K, self.V, self.n_pairs, self.n_queries = n_keys, n_vals, n_pairs, n_queries
        self.n_in = 2 * (n_keys + n_vals) + 1
        self.n_classes = n_vals
        self.seq_len = 2 * n_pairs + n_queries + 1
        self.out_steps = (self.seq_len - 1,)
        self.n_out = 1

    def make_batch(self, n, rng):
        x = torch.zeros(n, self.seq_len, self.n_in)
        y = torch.zeros(n, self.n_out, dtype=torch.long)
        for i in range(n):
            keys = rng.choice(self.K, size=self.n_pairs, replace=False)
            vals = rng.integers(0, self.V, size=self.n_pairs)
            t = 0
            for kk, vv in zip(keys, vals):
                x[i, t, kk] = 1.0
                x[i, t + 1, self.K + vv] = 1.0
                t += 2
            qs = rng.choice(self.n_pairs, size=self.n_queries, replace=False)
            for qi, q in enumerate(qs):
                x[i, t + qi, keys[q]] = 1.0
            x[i, -1, 2 * self.K + self.V] = 1.0
            y[i, 0] = int(vals[qs[0]])
        return x, y


class Copy:
    """L 个符号 → 清零 → 按序复现（多输出）。"""
    name = "copy"

    def __init__(self, n_sym=16, L=8):
        self.n_sym, self.L = n_sym, L
        self.n_in = n_sym
        self.n_classes = n_sym
        self.seq_len = 2 * L + 1
        self.out_steps = tuple(range(L + 1, 2 * L + 1))
        self.n_out = L

    def make_batch(self, n, rng):
        x = torch.zeros(n, self.seq_len, self.n_in)
        y = torch.zeros(n, self.n_out, dtype=torch.long)
        for i in range(n):
            s = rng.integers(0, self.n_sym, size=self.L)
            for t in range(self.L):
                x[i, t, s[t]] = 1.0
            y[i] = torch.from_numpy(s.astype("int64"))
        return x, y


class DelayedMatch:
    """dmts：t=0 给 cue，中间有干扰，t=T-2 给 query，判断是否同一个。"""
    name = "dmts"

    def __init__(self, n_sym=20, T=16, n_distract=1):
        self.n_sym, self.T, self.n_distract = n_sym, T, n_distract
        self.n_in = n_sym
        self.n_classes = 2
        self.seq_len = T
        self.out_steps = (T - 1,)
        self.n_out = 1

    def make_batch(self, n, rng):
        x = torch.zeros(n, self.T, self.n_in)
        y = torch.zeros(n, 1, dtype=torch.long)
        for i in range(n):
            cue = int(rng.integers(0, self.n_sym))
            match = bool(rng.random() < 0.5)
            q = cue if match else int(rng.integers(0, self.n_sym - 1))
            if not match and q >= cue:
                q += 1
            x[i, 0, cue] = 1.0
            for d in range(self.n_distract):
                pos = int(rng.integers(1, self.T - 2))
                x[i, pos, int(rng.integers(0, self.n_sym))] = 1.0
            x[i, self.T - 2, q] = 1.0
            y[i, 0] = 1 if match else 0
        return x, y


class MQARUnique(MQAR):
    """同 MQAR 但 value 无放回抽样（n_pairs ≤ V）：检验 §4fm 的重复值计数捷径。

    无重复时 count-max 只能随机破平 → 机会率 1/V。
    """

    def __init__(self, n_pairs=4, n_queries=2, n_keys=32, n_vals=16):
        super().__init__(n_keys=n_keys, n_vals=n_vals, n_pairs=n_pairs, n_queries=n_queries)
        self.name = "mqaru"

    def make_batch(self, n, rng):
        x = torch.zeros(n, self.seq_len, self.n_in)
        y = torch.zeros(n, self.n_out, dtype=torch.long)
        for i in range(n):
            keys = rng.choice(self.K, size=self.n_pairs, replace=False)
            vals = rng.choice(self.V, size=self.n_pairs, replace=False)
            t = 0
            for kk, vv in zip(keys, vals):
                x[i, t, kk] = 1.0
                x[i, t + 1, self.K + vv] = 1.0
                t += 2
            qs = rng.choice(self.n_pairs, size=self.n_queries, replace=False)
            for qi, q in enumerate(qs):
                x[i, t + qi, keys[q]] = 1.0
            x[i, -1, 2 * self.K + self.V] = 1.0
            y[i, 0] = int(vals[qs[0]])
        return x, y


TASKS = {
    "mqar4": lambda: MQAR(n_pairs=4),
    "mqar8": lambda: MQAR(n_pairs=8),
    "mqar4u": lambda: MQARUnique(n_pairs=4),
    "mqar8u": lambda: MQARUnique(n_pairs=8),
    "copy8": lambda: Copy(L=8),
    "copy16": lambda: Copy(L=16),
    "dmts": lambda: DelayedMatch(),
}


def get(name):
    return TASKS[name]()
