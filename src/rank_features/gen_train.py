"""Stage 1: sharded KataGo-input training rows for HumanSL fine-tuning.

Training pool only (role 0 in data/games.npz: neither the 880 fit-pool players nor the 150 T2-4 val
players) and HD in {0,1}. Hard fails if a fit/val player appears. Per game: ``runs`` runs of 4
consecutive moves (non-pass positions only). Target-side positions are always kept; opponent-side
positions only in HD0 games. Komi 6.5 (HD0) / 0.5 (HD1), Japanese rules.

Usage (sbatch / job array): gen_train.py --shard i --num-shards S --workers W --runs R
Output: <rank_work>/train_rows/shard_{i:03d}_{part:03d}.npz
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402
import kgfeat as K  # noqa: E402

from go_rank_v2.store import GameStore  # noqa: E402

STORE = GP.path("t2_store")
WORK = GP.path("rank_work")
OUT = WORK / "train_rows"
RUN_LEN = 4
SEED = 20261108

_store = None
_games = None


def _init():
    global _store, _games
    _store = GameStore(STORE)
    _games = dict(np.load(WORK / "data" / "games.npz"))


def banned_players():
    players = json.loads((WORK / "data" / "players.json").read_text())
    return set(players["fit_players"]) | set(players["val_players"])


def game_rows(gi: int, runs: int):
    f, g = int(_games["file_idx"][gi]), int(_games["g"][gi])
    rec = _store.record(f, g)
    moves = np.asarray(rec.moves)
    movers = np.asarray(rec.movers, dtype=bool)
    n = len(moves)
    hd = int(_games["hd"][gi])
    tb = bool(_games["target_black"][gi])
    rng = np.random.default_rng([SEED, gi])
    if n < RUN_LEN + 1:
        return None
    n_runs = min(runs, max(1, (n - RUN_LEN) // RUN_LEN))
    starts = np.sort(rng.choice(n - RUN_LEN + 1, size=n_runs, replace=False))
    pos = sorted({int(s) + k for s in starts for k in range(RUN_LEN)})
    keep = [t for t in pos if moves[t] != K.PASS and (movers[t] == tb or hd == 0)]
    if not keep:
        return None
    komi = 6.5 if hd == 0 else 0.5
    binp, glob, mv, pla_black = K.GameReplay(moves, movers, komi).inputs(keep)
    is_target = pla_black == tb
    return {
        "bin": K.pack_bin(binp), "glob": glob, "move": mv.astype(np.int16),
        "cls": np.full(len(keep), int(_games["rank"][gi]), np.int8), "is_target": is_target,
        "hd": np.full(len(keep), hd, np.int8), "pla_black": pla_black,
        "game": np.full(len(keep), gi, np.int32), "turn": np.asarray(keep, np.int16),
    }


def work(args):
    shard, part, gis, runs = args
    path = OUT / f"shard_{shard:03d}_{part:03d}.npz"
    if path.exists():
        with np.load(path) as z:
            return {"part": part, "rows": int(len(z["move"])), "skipped": True}
    rows, failed = [], 0
    t0 = time.time()
    for gi in gis:
        try:
            r = game_rows(int(gi), runs)
        except Exception:  # noqa: BLE001  (illegal move sequences in the KataGo board)
            failed += 1
            continue
        if r is not None:
            rows.append(r)
    out = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]} if rows else {}
    tmp = OUT / f".shard_{shard:03d}_{part:03d}.partial.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, **out)
    tmp.replace(path)
    return {"part": part, "rows": int(len(out.get("move", []))), "failed_games": failed,
            "seconds": round(time.time() - t0, 1)}


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run under sbatch")
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--runs", type=int, required=True)
    ap.add_argument("--games-per-part", type=int, default=2000)
    ap.add_argument("--limit-games", type=int, default=0, help="smoke: only the first N games of this shard")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    games = dict(np.load(WORK / "data" / "games.npz"))
    store = GameStore(STORE)
    banned = banned_players()
    sel = np.nonzero((games["role"] == 0) & games["ok"] & np.isin(games["hd"], [0, 1]))[0]
    # leak guard: the player of every selected game must be outside the fit pool and the val set
    offsets = np.concatenate([[0], np.cumsum([fs.n for fs in store.files])])
    for f, fs in enumerate(store.files):
        local = sel[(sel >= offsets[f]) & (sel < offsets[f + 1])] - offsets[f]
        players = set(np.asarray(fs.player_id)[local].astype(str).tolist())
        bad = players & banned
        if bad:
            raise SystemExit(f"LEAK: {len(bad)} fit/val players in training selection (file {f})")
    rng = np.random.default_rng(SEED)
    order = sel[rng.permutation(len(sel))]
    mine = order[args.shard::args.num_shards]
    if args.limit_games:
        mine = mine[:args.limit_games]
    parts = [(args.shard, i, mine[s:s + args.games_per_part], args.runs)
             for i, s in enumerate(range(0, len(mine), args.games_per_part))]
    print(json.dumps({"shard": args.shard, "num_shards": args.num_shards, "games": int(len(mine)),
                      "parts": len(parts), "selected_total": int(len(sel)), "runs": args.runs}), flush=True)
    t0 = time.time()
    total = 0
    with mp.get_context("fork").Pool(args.workers, initializer=_init) as pool:
        for res in pool.imap_unordered(work, parts):
            total += res["rows"]
            print(json.dumps(dict(res, total_rows=total, elapsed=round(time.time() - t0, 1))), flush=True)
    manifest = {"shard": args.shard, "num_shards": args.num_shards, "games": int(len(mine)), "rows": total,
                "runs": args.runs, "run_len": RUN_LEN, "seconds": round(time.time() - t0, 1),
                "kgfeat_sha256": __import__("hashlib").sha256((CODE / "kgfeat.py").read_bytes()).hexdigest()}
    (OUT / f"manifest_shard_{args.shard:03d}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
