#!/usr/bin/env python3
"""Phase 3: rebuild the game store for xtask's new-set-like evaluation pools (compute node only).

Reads xtask's pools.json read-only (12 meta-val pools: 600 candidates x 10 games, 400 questions of
1/2/3/5 games), re-reads every game from the raw training CSVs by ``file:ordinal``, binds each
SGF to the frozen index (sha256, player, colour, split == 'val') and replays it with the frozen
parser. Output format matches build_eval.py (games.npz + handles.json), so embed_eval.py works.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import t1core  # noqa: E402
import gopaths as GP  # noqa: E402

csv.field_size_limit(50_000_000)
INDEX = GP.path("index_db")
TRAIN_DIR = GP.path("train_csv")
POOLS = GP.path("harness_pools")


def handle_of(key):
    tag, fname, ordinal = key.split(":")
    if tag != "tr":
        raise SystemExit(f"unexpected game key {key!r}")
    return f"{fname}:{int(ordinal)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pools", type=Path, default=POOLS)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("reads the index and training CSVs: run inside Slurm")
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=False)
    raw = args.pools.read_bytes()
    source = json.loads(raw)
    pools = []
    for p in source["pools"]:
        pools.append({
            "name": p["name"], "design": p["design"],
            "candidates": [{"player": c["player"], "games": [handle_of(g) for g in c["games"]],
                            "colors": list(c["colors"])} for c in p["candidates"]],
            "questions": [{"player": q["player"], "k": int(q["k"]), "games": [handle_of(g) for g in q["games"]],
                           "colors": list(q["colors"])} for q in p["questions"]]})
    owner, colour = {}, {}
    for p in pools:
        if len(p["candidates"]) != 600 or len(p["questions"]) != 400:
            raise SystemExit(f"{p['name']}: unexpected pool shape")
        names = [c["player"] for c in p["candidates"]]
        if len(set(names)) != len(names):
            raise SystemExit(f"{p['name']}: duplicate candidate")
        support = set()
        for c in p["candidates"]:
            if len(c["games"]) != 10 or len(set(c["games"])) != 10:
                raise SystemExit(f"{p['name']}: candidate without 10 distinct games")
            support.update(c["games"])
        for q in p["questions"]:
            if q["player"] not in set(names) or len(q["games"]) != q["k"] or support & set(q["games"]):
                raise SystemExit(f"{p['name']}: bad question")
        for item in p["candidates"] + p["questions"]:
            for h, col in zip(item["games"], item["colors"]):
                if owner.setdefault(h, item["player"]) != item["player"] or colour.setdefault(h, col) != col:
                    raise SystemExit("a game has two owners or colours")
    needed = set(owner)
    with closing(sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)) as con:
        index = {}
        for file, ordinal, pid, col, split, digest in con.execute(
                "SELECT file, ordinal, player_id, color, split, sgf_sha256 FROM games WHERE split='val'"):
            h = f"{file}:{ordinal}"
            if h in needed:
                index[h] = (pid, col, bytes(digest))
    missing = needed - set(index)
    if missing:
        raise SystemExit(f"{len(missing)} evaluation games are not meta-val games in the index")
    for h in needed:
        if index[h][0] != owner[h] or index[h][1] != colour[h]:
            raise SystemExit(f"index disagrees with the pools for {h}")
    by_file = {}
    for h in needed:
        f, o = h.rsplit(":", 1)
        by_file.setdefault(f, set()).add(int(o))
    contents = {}
    for f in sorted(by_file):
        want = by_file[f]
        with (TRAIN_DIR / f).open(newline="", encoding="utf-8-sig") as handle:
            for ordinal, row in enumerate(csv.DictReader(handle), 1):
                if ordinal in want:
                    h = f"{f}:{ordinal}"
                    text = row["sgf_content"]
                    pid, col, digest = index[h]
                    if hashlib.sha256(text.encode("utf-8")).digest() != digest or row["player_id"] != pid:
                        raise SystemExit(f"CSV/index mismatch at {h}")
                    contents[h] = (text, col)
    if set(contents) != needed:
        raise SystemExit("some evaluation games were not found in the CSVs")
    handles = sorted(needed)
    replayed = t1core.replay_all([(h, contents[h][0], contents[h][1], "legacy") for h in handles], args.workers)
    parts = {k: [] for k in ("point", "black", "start", "end")}
    offsets, target_black, ok, errors = [0], [], [], Counter()
    for (h, rec, err, _hs) in replayed:
        ok.append(rec is not None)
        if rec is None:
            errors[err] += 1
            rec = (np.zeros(0, np.uint16), np.zeros(0, bool), np.zeros(0, np.int16), np.zeros(0, np.int16),
                   contents[h][1] == "B")
        for k, arr in zip(("point", "black", "start", "end"), rec[:4]):
            parts[k].append(arr)
        offsets.append(offsets[-1] + len(rec[0]))
        target_black.append(bool(rec[4]))
    np.savez(args.out / "games.npz", point=np.concatenate(parts["point"]).astype(np.uint16),
             black=np.concatenate(parts["black"]).astype(bool),
             start=np.concatenate(parts["start"]).astype(np.int16),
             end=np.concatenate(parts["end"]).astype(np.int16),
             offsets=np.asarray(offsets, np.int64), target_black=np.asarray(target_black, bool),
             ok=np.asarray(ok, bool))
    (args.out / "handles.json").write_text(json.dumps(handles) + "\n")
    manifest = {"source": str(args.pools), "source_sha256": hashlib.sha256(raw).hexdigest(), "pools": pools}
    body = json.dumps(manifest, sort_keys=True).encode() + b"\n"
    (args.out / "manifest.json").write_bytes(body)
    summary = {"job_id": os.environ.get("SLURM_JOB_ID"), "source": str(args.pools),
               "source_sha256": manifest["source_sha256"], "manifest_sha256": hashlib.sha256(body).hexdigest(),
               "games_npz_sha256": t1core.sha256_file(args.out / "games.npz"),
               "pools": {p["name"]: {"design": p["design"],
                                     "distinct_question_players": len({q["player"] for q in p["questions"]}),
                                     "questions_by_k": dict(Counter(q["k"] for q in p["questions"]))}
                         for p in pools},
               "players": len({c["player"] for p in pools for c in p["candidates"]}),
               "games": len(handles), "colours": dict(Counter(colour.values())),
               "replay_errors": dict(errors), "wall_seconds": time.time() - t0}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "pools"}), flush=True)


if __name__ == "__main__":
    main()
