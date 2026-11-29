#!/usr/bin/env python3
"""Style back end of the final system: per-member PLDA scoring (rule B2, bk_rules.py) and learned non-negative fusion (F1).

  Store          harness embeddings: several npz files over the same game set, arrays "<model>_<sym0|tta>"
  EmbDir         embeddings of the real new pools: embeddings_{pub2,priv2}.npz
  OOP            between-player statistics source of rule B2: the harness players that occupy no slot of the scored pool
                 (all harness players for the real pools)
  member_matrix  (questions x candidates) score matrix of one member under a rule
  combine        sum_m w_m * rowz(S_m)
  fused_harness  fusion weights: leave-one-D1-pool-out for D1 pools, all D1 pools for D2 pools, all 12 pools for the real pools
  real_features  per-game rank features of the real pools (used by the two auxiliary terms)

The functions between the two marker lines are copied unchanged from the pipeline that produced the submitted file.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import bk_rules as BR  # noqa: E402
import xeval as XE  # noqa: E402
import xeval_r1b as RB  # noqa: E402

csv.field_size_limit(50_000_000)
HD_RE = re.compile(r"HD\[(\d+)\]")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================ copied unchanged (begin)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def jload(p):
    return json.loads(Path(p).read_text())


def jdump(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=1, default=float) + "\n")


def handle(key):
    tag, fname, ordinal = key.split(":")
    if tag != "tr":
        raise RuntimeError(f"unexpected key {key}")
    return f"{fname}:{int(ordinal)}"


class Store:
    """t1-format harness embeddings (several npz, same game set); later files override earlier ones per array."""

    def __init__(self, paths):
        self.arr, self.origin, self.overrides, self.index, self.valid, order = {}, {}, {}, None, None, None
        for path in paths:
            with np.load(path, allow_pickle=False) as z:
                keys = [str(k) for k in z["keys"]]
                if self.index is None:
                    order, self.index, self.valid, perm = keys, {k: i for i, k in enumerate(keys)}, z["valid"].copy(), None
                else:
                    if len(keys) != len(order) or set(keys) != set(self.index):
                        raise RuntimeError(f"{path}: different game set")
                    own = {k: i for i, k in enumerate(keys)}
                    perm = np.asarray([own[k] for k in order])
                    self.valid &= z["valid"][perm]
                for name in z.files:
                    if name.endswith("_sym0") or name.endswith("_tta"):
                        a = z[name] if perm is None else z[name][perm]
                        if name in self.arr:
                            prev = self.arr[name]
                            self.overrides[name] = {"from": self.origin[name], "to": str(path), "bitwise_equal": bool(np.array_equal(prev, a)),
                                                    "max_abs_diff": float(np.max(np.abs(prev.astype(np.float64) - a)))}
                        self.arr[name], self.origin[name] = a, str(path)

    def get(self, keys, model, kind):
        return self.arr[f"{model}_{kind}"][[self.index[handle(k)] for k in keys]].astype(np.float64)


class EmbDir:
    """embeddings_{pub2,priv2}.npz of a reopen run, addressed by '<pool>|<reopen key>'."""

    def __init__(self, d):
        self.z = {}
        for pref in ("pub2", "priv2"):
            z = np.load(Path(d) / f"embeddings_{pref}.npz", allow_pickle=True)
            if not bool(np.all(z["valid"])):
                raise RuntimeError(f"{d}: {pref} has invalid games")
            keys = z["keys"].tolist()
            self.z[pref] = (keys, {k: i for i, k in enumerate(keys)}, {f: z[f] for f in z.files if f not in ("keys", "valid")})

    def get(self, keys, model_, kind):
        _k, idx, arrs = self.z[keys[0].split("|")[0]]
        return arrs[f"{model_}_{kind}"][[idx[k.split("|", 1)[1]] for k in keys]].astype(np.float64)


DEFAULT_RULE = "gauss0.5"


STYLE_RULES = ("gauss0.5", "B1", "B2", "B3")


class OOP:
    """Between-player statistics source of the B rules: harness players (pools.json) and their games (a Store).
    Harness pool -> the players that occupy no slot of it; any other pool name (pub2/priv2) -> all harness players.
    Same construction as bk_score.py (players sorted; games per player = sorted union over all pools)."""

    def __init__(self, pools, store):
        self.store, pg, owner_of = store, {}, {}
        for p in pools:
            for item in p["candidates"] + p["questions"]:
                for g in item["games"]:
                    if owner_of.setdefault(g, item["player"]) != item["player"]:
                        raise RuntimeError(f"game {g} attached to two players")
                    pg.setdefault(item["player"], set()).add(g)
        self.pg = {pl: sorted(gs) for pl, gs in pg.items()}
        self.all = sorted(self.pg)
        self.inside = {p["name"]: {c["player"] for c in p["candidates"]} | {q["player"] for q in p["questions"]} for p in pools}

    def games(self, pool_name, model_, kind):
        ins = self.inside.get(pool_name)
        players = self.all if ins is None else [pl for pl in self.all if pl not in ins]
        keys = [g for pl in players for g in self.pg[pl]]
        owner = np.concatenate([np.full(len(self.pg[pl]), i) for i, pl in enumerate(players)])
        return self.store.get(keys, model_, kind), owner


def member_matrix(pool, pool_name, emb, member, rule, oop):
    """(questions x candidates) score matrix of one member under a rule."""
    nc, nq = len(pool["candidates"]), len(pool["questions"])
    arrs = XE.pool_arrays(pool, emb, [tuple(member)])
    if rule == DEFAULT_RULE:
        return XE.style_scores(arrs, nc, nq, "gauss0.5")
    from threadpoolctl import threadpool_limits
    (cv, co, qv, qo), = arrs
    ox, owner = oop.games(pool_name, member[0], member[1])
    with threadpool_limits(1):  # the back-end study scored the B rules with single-threaded BLAS (bit for bit)
        if rule == "B1":
            return BR.b1_scores(cv, co, qv, qo, nc, nq, ox, owner)[0]
        return BR.b23_scores(cv, co, qv, qo, nc, nq, ox, owner, want=(rule,))[0][rule]


def combine(mats, weights=None):
    """Equal weight: raw mean summed in member order (= xeval.style_scores); else sum_m w_m zrow(S_m) (F1)."""
    if weights is None:
        total = None
        for s in mats:
            total = s if total is None else total + s
        return total / len(mats)
    return np.tensordot(np.asarray(weights, np.float64), np.stack([XE.zrow(s) for s in mats]), axes=1)


def fused_harness(per_pool, pools, truths_by, fusion):
    """per_pool: {pool name: [member matrices]} -> ({pool name: ensemble matrix}, fusion record or None).
    F1: D1 pool i <- weights fitted on the other D1 pools; D2 <- all D1; 'all12' (all harness pools) kept for the real pools."""
    if fusion is None:
        return {p["name"]: combine(per_pool[p["name"]]) for p in pools}, None
    names = [p["name"] for p in pools]
    d1n = [p["name"] for p in pools if p["design"] == "D1"]

    def fit(train):
        return BR.f1_fit([np.stack([XE.zrow(s) for s in per_pool[n]]) for n in train], [truths_by[n] for n in train])
    out, lopo = {}, {}
    for n in d1n:
        w, info = fit([m for m in d1n if m != n])
        out[n] = combine(per_pool[n], w)
        lopo[n] = {"w": w.tolist(), **info}
    wd1, infod1 = fit(d1n)
    for p in pools:
        if p["design"] != "D1":
            out[p["name"]] = combine(per_pool[p["name"]], wd1)
    w12, info12 = fit(names)
    return out, {"kind": "f1", "lopo": lopo, "d1_all": wd1.tolist(), "d1_all_fit": infod1, "all12": w12.tolist(), "all12_fit": info12}


# =========================================================================== emb


# ============================================================================ copied unchanged (end)


def real_features(target_npz, opp_dir, tests_dir):
    """Per-game rank features of the real new pools.
    lt / nt: summed class log-likelihoods and number of the target player's moves (rank_features/hsl_real.py),
    lo / no: the same for the opponent's moves (rank_features/hsl_opp.py), hd: handicap tag, col: colour of the target.
    Same logic as the development pipeline, with the three locations passed in."""
    zt = np.load(target_npz)
    G = {k: {"lt": RB.cen(l.astype(np.float64)), "nt": int(n)} for k, l, n in zip(zt["keys"].tolist(), zt["ll"], zt["n"])}
    for p in sorted(Path(opp_dir).glob("hsl_opp_m1_shard*.npz")):
        zo = np.load(p)
        for k, l, n in zip(zo["keys"].tolist(), zo["ll"], zo["n"]):
            G[k]["lo"] = RB.cen(l.astype(np.float64))
            G[k]["no"] = int(n)
    tests = Path(tests_dir)
    for pool, tag in (("pub2", "public"), ("priv2", "private")):
        with (tests / f"player_identification_candidates2_{tag}.csv").open(newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                m = HD_RE.search(r["sgf_content"])
                G[f"{pool}|c:{r['game_id']}"].update(hd=int(m.group(1)) if m else 0, col=r["color"].strip().upper())
        with (tests / f"player_identification_test2_{tag}.csv").open(newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                for i in range(int(r["num_games"])):
                    m = HD_RE.search(r[f"sgf_{i + 1}"])
                    G[f"{pool}|q:{r['question_id']}:{i}"].update(hd=int(m.group(1)) if m else 0, col=r[f"color_{i + 1}"].strip().upper())
    if any(not {"lt", "nt", "lo", "no", "hd", "col"} <= set(g) for g in G.values()):
        raise RuntimeError("incomplete real per-game features")
    return G
