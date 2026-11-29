#!/usr/bin/env python3
"""kgext: deterministic subset of the external store for HumanSL token extraction (PLAN.md section 1).

  python kgext_subset.py --out <X>/tokens/subset [--players 38000 --games 20 --seed 20261113 --workers 24]

Writes <out>/entries.npz (key, entry, player, target_black, ha, n_moves, own_tokens, mv_off), <out>/moves.bin
(SGF letter pairs of every entry's game, Black first, no passes) and <out>/subset.json (aggregates only).
Moves come from the consolidated records and must equal the store's stone-interval move order (100 %).
No player name is read into the output: players are store indices.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402

EXT = GP.path("ext_store")
CONS = GP.path("ext_consolidated")
SIZE = 19
MAX_TOK = 256
TOKEN_BYTES = 384 * 2 * 2 + 8 * 2 + 3 * 2  # 1,558
TOK_PER_GPU_H = 1.55e6
CAP_BYTES = 150e9
CAP_GPU_H = 60.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def safe_gid(gid):
    """build_ext_store.safe_gid (copied)."""
    import re
    if re.match(r"[A-Za-z0-9._-]{1,64}\Z", gid):
        return gid
    return "h" + hashlib.blake2b(gid.encode("utf-8", "backslashreplace"), digest_size=8).hexdigest()


def decode_moves(mv):
    """build_ext_store.decode_moves: 'pd..' -> store points (sgfmill row*19+col, row 0 = bottom)."""
    code = np.frombuffer(mv.encode("ascii"), dtype=np.uint8).reshape(-1, 2).astype(np.int16) - 97
    return ((SIZE - 1 - code[:, 1]) * SIZE + code[:, 0]).astype(np.int64)


def moves_to_sgf(mv: str) -> str:
    """Minimal SGF of an alternating, pass-free move string (Black first)."""
    return "(;GM[1]FF[4]SZ[19]" + "".join(f";{'BW'[i & 1]}[{mv[2 * i:2 * i + 2]}]" for i in range(len(mv) // 2)) + ")"


def largest_remainder(total, weights):
    w = np.asarray(weights, np.float64)
    q = total * w / w.sum()
    n = np.floor(q).astype(np.int64)
    for i in np.argsort(-(q - n), kind="stable")[: total - int(n.sum())]:
        n[i] += 1
    return n


def select(player_src, entries_of, own_tokens, *, n_players, n_games, seed, cap_tokens):
    """Pure selection rule. player_src: (P,) source names; entries_of: list of entry-index arrays per player;
    own_tokens: (E,) min(own moves, 256). Returns (players in manifest order, entries per player, report)."""
    rng = np.random.default_rng(seed)
    srcs = sorted(set(player_src.tolist()))
    elig = {s: np.array([p for p in np.nonzero(player_src == s)[0] if len(entries_of[p]) >= n_games], np.int64) for s in srcs}
    quota = largest_remainder(n_players, [int((player_src == s).sum()) for s in srcs])
    chosen = []
    for s, q in zip(srcs, quota):
        if len(elig[s]) < q:
            raise ValueError(f"source {s}: {len(elig[s])} eligible < quota {q}")
        chosen.append(rng.permutation(elig[s])[:q])
    chosen = np.concatenate(chosen)
    picks = {int(p): np.sort(rng.choice(entries_of[p], n_games, replace=False)) for p in chosen}
    order = rng.permutation(chosen)
    tok = np.array([int(own_tokens[picks[int(p)]].sum()) for p in order], np.int64)
    keep = int(np.searchsorted(np.cumsum(tok), cap_tokens, side="right"))  # longest prefix within the caps
    rep = {"quota": {s: int(q) for s, q in zip(srcs, quota)}, "eligible": {s: int(len(e)) for s, e in elig.items()},
           "dropped_for_caps": int(len(order) - keep)}
    order = order[:keep]
    return order, [picks[int(p)] for p in order], rep


# --------------------------------------------------------------------------- consolidated scan (pool workers)
_WANT = None


def _scan_part(path):
    out, n, dup = {}, 0, 0  # key -> list of (ha, mv) candidates (duplicates resolved against the store later)
    with gzip.open(path, "rb") as fh:
        for raw in fh:
            n += 1
            try:
                obj = json.loads(raw)
                key = f"{obj['src']}:{safe_gid(obj['gid'])}"
            except Exception:  # noqa: BLE001 - the builder rejected such lines too
                continue
            if key in _WANT:
                ha = obj.get("ha", 0)
                if isinstance(ha, str) and ha.strip() in ("", "0"):
                    ha = 0
                if key in out:
                    dup += 1
                out.setdefault(key, []).append((ha if type(ha) is int else -1, str(obj.get("mv", ""))))  # noqa: E721
    return str(path), n, dup, out


_ST = None


def _verify(args):
    """For a chunk of (entry, [mv candidates]): index of the candidate whose moves equal the store's stone-interval
    move order (Black first, alternating, starts 1..n), or -1."""
    global _ST
    if _ST is None:
        d = EXT / "train"
        _ST = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("point", "black", "start", "stone_offsets", "target_black")}
    res = []
    for e, cands in args:
        s0, s1 = int(_ST["stone_offsets"][e]), int(_ST["stone_offsets"][e + 1])
        st = np.asarray(_ST["start"][s0:s1], np.int64)
        o = np.argsort(st, kind="stable")
        pts = np.asarray(_ST["point"][s0:s1], np.int64)[o]
        blk = np.asarray(_ST["black"][s0:s1], bool)[o]
        n = len(st)
        good = np.array_equal(st[o], np.arange(1, n + 1)) and np.array_equal(blk, (np.arange(n) % 2) == 0)
        hit = -1
        for j, mv in enumerate(cands):
            try:
                if good and len(mv) == 2 * n and np.array_equal(pts, decode_moves(mv)):
                    hit = j
                    break
            except Exception:  # noqa: BLE001 - malformed candidate
                pass
        res.append(hit)
    return res


def main():
    global _WANT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--players", type=int, default=38000)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    if (args.out / "subset.json").exists():
        raise SystemExit(f"{args.out} already built")
    t0 = time.time()
    tr = EXT / "train"
    meta = json.loads((EXT / "meta.json").read_text())
    handles = json.loads((tr / "games.json").read_text())["handles"]  # player names in this file are not read
    gp = np.load(tr / "game_player.npy")
    tb = np.load(tr / "target_black.npy")
    toff = np.load(tr / "target_offsets.npy")
    own = np.diff(toff).astype(np.int64)
    own_tokens = np.minimum(own, MAX_TOK)
    n_p = int(gp.max()) + 1
    order = np.argsort(gp, kind="stable")
    bounds = np.searchsorted(gp[order], np.arange(n_p + 1))
    entries_of = [order[bounds[i]:bounds[i + 1]] for i in range(n_p)]
    player_src = np.array([handles[int(entries_of[p][0])].split(":", 1)[0] for p in range(n_p)])
    log(f"store: {len(handles)} entries, {n_p} players, {time.time() - t0:.0f} s")
    cap_tokens = min(CAP_BYTES / TOKEN_BYTES, CAP_GPU_H * TOK_PER_GPU_H)
    players, picks, rep = select(player_src, entries_of, own_tokens, n_players=args.players, n_games=args.games,
                                 seed=args.seed, cap_tokens=cap_tokens)
    ent = np.concatenate(picks)
    pl = np.repeat(players, [len(x) for x in picks])
    keys = [handles[int(e)] for e in ent]
    for e, k in zip(ent[:1000], keys[:1000]):
        if (k[-1] == "B") != bool(tb[e]):
            raise RuntimeError("handle colour differs from target_black")
    gkeys = {k.rsplit(":", 1)[0] for k in keys}
    log(f"selected {len(players)} players, {len(ent)} entries, {len(gkeys)} games")
    # consolidated records of the selected games
    _WANT = gkeys
    parts = [CONS / p["dir"] / p["name"] for p in meta["parts"] if p["src"] in set(player_src[players].tolist())]
    found, lines, dups = {}, 0, 0
    with get_context("fork").Pool(args.workers) as pool:
        for path, n, dup, out in pool.imap_unordered(_scan_part, parts):
            lines += n
            dups += dup
            for k, v in out.items():
                if k in found:
                    dups += 1
                found.setdefault(k, []).extend(v)
    missing = len(gkeys) - len(found)
    log(f"scan: {len(parts)} parts, {lines} lines, found {len(found)}/{len(gkeys)}, duplicate keys {dups}, {time.time() - t0:.0f} s")
    if missing:
        raise RuntimeError(f"consolidated lookup: {missing} selected games not found")
    cand = [found[k.rsplit(":", 1)[0]] for k in keys]
    chunks = [list(zip(ent[i:i + 2000].tolist(), [[mv for _h, mv in c] for c in cand[i:i + 2000]])) for i in range(0, len(ent), 2000)]
    with get_context("fork").Pool(args.workers) as pool:
        hit = [h for part in pool.map(_verify, chunks) for h in part]
    bad = sum(h < 0 for h in hit)
    log(f"verify: {bad} mismatches of {len(ent)}, {time.time() - t0:.0f} s")
    if bad:
        raise RuntimeError(f"{bad} entries whose consolidated moves differ from the store")
    ha = np.array([c[h][0] for c, h in zip(cand, hit)], np.int8)
    mvs = [c[h][1] for c, h in zip(cand, hit)]
    if not set(np.unique(ha).tolist()) <= {0, 1}:
        raise RuntimeError(f"unexpected ha values {np.unique(ha).tolist()}")
    n_moves = np.array([len(m) // 2 for m in mvs], np.int32)
    mv_off = np.concatenate([[0], np.cumsum(2 * n_moves.astype(np.int64))])
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / "moves.bin.partial"
    with open(tmp, "wb") as fh:
        for m in mvs:
            fh.write(m.encode("ascii"))
    os.replace(tmp, args.out / "moves.bin")
    np.savez(args.out / "entries.partial.npz", key=np.array(keys), entry=ent.astype(np.int64), player=pl.astype(np.int32),
             target_black=tb[ent].astype(bool), ha=ha, n_moves=n_moves, own_tokens=own_tokens[ent].astype(np.int32), mv_off=mv_off)
    os.replace(args.out / "entries.partial.npz", args.out / "entries.npz")
    T = int(own_tokens[ent].sum())
    src_of = player_src[pl]
    rep |= {"params": vars(args) | {"out": str(args.out)}, "store": str(EXT), "store_meta_sha256": hashlib.sha256((EXT / "meta.json").read_bytes()).hexdigest(),
            "players": int(len(players)), "entries": int(len(ent)), "unique_games": int(len(gkeys)),
            "players_per_source": {s: int((player_src[players] == s).sum()) for s in sorted(set(player_src.tolist()))},
            "entries_per_source": {s: int((src_of == s).sum()) for s in sorted(set(src_of.tolist()))},
            "entries_black": int(tb[ent].sum()), "ha_counts": {str(v): int((ha == v).sum()) for v in (0, 1)},
            "predicted_tokens": T, "predicted_bytes": T * TOKEN_BYTES, "predicted_gpu_h": T / TOK_PER_GPU_H,
            "caps": {"bytes": CAP_BYTES, "gpu_h": CAP_GPU_H, "token_bytes": TOKEN_BYTES, "tokens_per_gpu_h": TOK_PER_GPU_H},
            "moves_quantiles": {f"q{q}": float(np.quantile(n_moves, q / 100)) for q in (0, 5, 50, 95, 100)},
            "consolidated": {"parts": len(parts), "lines": lines, "found": len(found), "duplicate_keys": dups},
            "verified_entries": int(len(ent)), "verify_mismatches": int(bad), "verify_pass": True,
            "sha256": {n: hashlib.sha256((args.out / n).read_bytes()).hexdigest() for n in ("entries.npz", "moves.bin")},
            "job": os.environ.get("SLURM_JOB_ID"), "seconds": time.time() - t0}
    (args.out / "subset.json").write_text(json.dumps(rep, indent=1) + "\n")
    log("subset", json.dumps({k: rep[k] for k in ("players", "entries", "predicted_tokens", "predicted_bytes", "predicted_gpu_h", "dropped_for_caps")}))


if __name__ == "__main__":
    main()
