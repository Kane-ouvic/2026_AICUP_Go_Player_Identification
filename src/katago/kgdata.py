"""Read the kgstyle token shards written by kg_tokens.py (memory-mapped, read only)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DIM = 384
NSC = 8
NO_MOVE = 361


def _mm(path, dtype, shape):
    if shape[0] == 0:
        return np.zeros(shape, dtype)
    return np.memmap(path, dtype=dtype, mode="r", shape=tuple(shape))


class TokenGroup:
    """All shards of one group. ``index[key] = (shard, start, n)``; ``info[key]`` = per-game record."""

    def __init__(self, root, group):
        d = Path(root) / group
        dones = sorted(d.glob("r*/done.json"))
        if not dones:
            raise FileNotFoundError(f"no shards under {d}")
        worlds = set()
        self.pt, self.pool, self.sc, self.meta = [], [], [], []
        self.index, self.info, self.stats = {}, {}, []
        for si, dj in enumerate(dones):
            done = json.loads(dj.read_text())
            worlds.add(done["world"])
            sd, n = dj.parent, int(done["tokens"])
            self.pt.append(_mm(sd / "pt.bin", np.float16, (n, DIM)))
            self.pool.append(_mm(sd / "pool.bin", np.float16, (n, DIM)))
            self.sc.append(_mm(sd / "sc.bin", np.float16, (n, NSC)))
            self.meta.append(_mm(sd / "meta.bin", np.int16, (n, 3)))
            for g in json.loads((sd / "games.json").read_text()):
                if g["key"] in self.index:
                    raise RuntimeError(f"duplicate key {g['key']}")
                self.index[g["key"]] = (si, int(g["start"]), int(g["n"]))
                self.info[g["key"]] = g
            self.stats.append(done)
        if len(worlds) != 1 or len(dones) != worlds.pop():
            raise RuntimeError(f"{d}: incomplete shard set ({len(dones)} shards)")
        self.tokens = sum(int(s["tokens"]) for s in self.stats)

    def n(self, key):
        return self.index[key][2]

    def get(self, key, lo=0, hi=None):
        s, a, n = self.index[key]
        hi = n if hi is None else min(hi, n)
        return (self.pt[s][a + lo:a + hi], self.pool[s][a + lo:a + hi], self.sc[s][a + lo:a + hi], self.meta[s][a + lo:a + hi])


def collate(items, k=None):
    """items: list of (pt, pool, sc, meta) arrays -> dict of padded numpy arrays."""
    k = k or max(1, max(len(it[0]) for it in items))
    b = len(items)
    pt = np.zeros((b, k, DIM), np.float16)
    pool = np.zeros((b, k, DIM), np.float16)
    sc = np.zeros((b, k, NSC), np.float16)
    times = np.zeros((b, k), np.int64)
    points = np.full((b, k), NO_MOVE, np.int64)
    mask = np.zeros((b, k), bool)
    for i, (a, p, s, m) in enumerate(items):
        n = len(a)
        pt[i, :n], pool[i, :n], sc[i, :n] = a, p, s
        times[i, :n] = m[:, 0]
        points[i, :n] = m[:, 1]
        mask[i, :n] = True
    return {"pt": pt, "pool": pool, "sc": sc, "times": times, "points": points, "mask": mask}
