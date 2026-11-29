"""Round 2 prep: K1/K2 player split, duplicate-game guard, training masks, expand-game assignment.

* sgf_hash16 for all 1M games (t2-dense definition: sha256 of sgf_content with the first HD tag removed,
  first 16 hex), cross-checked against t2-dense's expand index.
* K1/K2: training-pool players (role 0), per class sorted then permuted by default_rng([20261109, class]);
  first round(n/2) -> K1.
* allowed_M{1,2}[game] = role 0, HD in {0,1}, player in K_j, and the game's hash does not occur in any game of
  the other half, the 880 fit players or the 150 val players.
Writes data/xfit_split.json, data/xfit_allowed.npz, data/sgf_hash16.npy, data/xfit_dups.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402
from go_rank_v2.store import RANKS, GameStore  # noqa: E402

STORE = GP.path("t2_store")
V11 = GP.path("train_csv_v11")
WORK = GP.path("rank_work")
DENSE = GP.path("rank_groups")
SEED = 20261109
HD_RE = re.compile(r"HD\[\d+\]")


def sgf_hash16(sgf: str) -> str:
    return hashlib.sha256(HD_RE.sub("", sgf, count=1).encode()).hexdigest()[:16]


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run under sbatch")
    t0 = time.time()
    store = GameStore(STORE)
    G = dict(np.load(WORK / "data" / "games.npz"))
    P = json.loads((WORK / "data" / "players.json").read_text())
    fit, val = set(P["fit_players"]), set(P["val_players"])
    offsets = np.concatenate([[0], np.cumsum([fs.n for fs in store.files])]).astype(np.int64)
    n_all = int(offsets[-1])
    players = np.empty(n_all, dtype=object)
    for f, fs in enumerate(store.files):
        players[offsets[f]:offsets[f + 1]] = np.asarray(fs.player_id).astype(str)
    # ---- hashes
    hashes = np.empty(n_all, dtype="U16")
    csv.field_size_limit(1 << 30)
    for f in range(len(store.files)):
        name = store.manifest["files"][f]["csv_name"]
        with open(V11 / name, newline="") as fh:
            r = csv.reader(fh)
            next(r)
            for i, row in enumerate(r):
                if row[0] != players[offsets[f] + i]:
                    raise SystemExit("row/player misalignment")
                hashes[offsets[f] + i] = sgf_hash16(row[4])
    np.save(WORK / "data" / "sgf_hash16.npy", hashes)
    print(json.dumps({"stage": "hashes", "seconds": round(time.time() - t0, 1)}), flush=True)
    # cross-check with t2-dense expand index
    mism, checked = 0, 0
    for g in ("expand", "expand2"):
        for e in json.loads((DENSE / g / "index" / "games.json").read_text()):
            idx = offsets[int(e["file_idx"])] + int(e["row_idx"]) - 2
            checked += 1
            mism += int(hashes[idx] != e["sgf_hash16"] or players[idx] != e["player_id"])
    if mism:
        raise SystemExit(f"hash/player mismatch vs t2-dense index: {mism}/{checked}")
    # ---- split
    role = G["role"]
    rank = G["rank"]
    train_mask = (role == 0) & G["ok"]
    pl_rank = {}
    for i in np.nonzero(train_mask)[0]:
        pl_rank.setdefault(players[i], int(rank[i]))
    K1, K2 = set(), set()
    for c in range(10):
        pool = sorted(p for p, r in pl_rank.items() if r == c)
        perm = np.random.default_rng([SEED, c]).permutation(len(pool))
        half = int(round(len(pool) / 2))
        K1.update(pool[i] for i in perm[:half])
        K2.update(pool[i] for i in perm[half:])
    if K1 & K2 or (K1 | K2) & (fit | val):
        raise SystemExit("split overlap")
    # ---- duplicates
    owners = defaultdict(set)   # hash -> set of tags
    tag_of = np.full(n_all, "", dtype=object)
    for i in range(n_all):
        p = players[i]
        t = "K1" if p in K1 else "K2" if p in K2 else "fit" if p in fit else "val" if p in val else "other"
        tag_of[i] = t
        owners[hashes[i]].add(t)
    def dup_with(i, tags):
        return bool(owners[hashes[i]] & tags)
    hd01 = np.isin(G["hd"], [0, 1])
    allowed = {}
    counts = {}
    for j, (mine, other) in enumerate((("K1", "K2"), ("K2", "K1")), start=1):
        base = train_mask & hd01 & np.asarray([t == mine for t in tag_of])
        bad = np.asarray([base[i] and dup_with(i, {other, "fit", "val"}) for i in range(n_all)])
        allowed[f"allowed_M{j}"] = base & ~bad
        counts[f"M{j}"] = {"games_half": int(base.sum()), "dropped_dup": int(bad.sum()),
                           "dropped_dup_other_half": int(sum(base[i] and dup_with(i, {other}) for i in np.nonzero(bad)[0])),
                           "dropped_dup_fit": int(sum(base[i] and dup_with(i, {"fit"}) for i in np.nonzero(bad)[0])),
                           "dropped_dup_val": int(sum(base[i] and dup_with(i, {"val"}) for i in np.nonzero(bad)[0])),
                           "games_allowed": int(allowed[f"allowed_M{j}"].sum())}
    # round-1 leakage check: training-pool games (full model) sharing a hash with fit / val games
    full_train = train_mask & hd01
    fit_idx = np.nonzero(np.asarray([t == "fit" for t in tag_of]))[0]
    val_idx = np.nonzero(np.asarray([t == "val" for t in tag_of]))[0]
    train_hashes = set(hashes[full_train].tolist())
    counts["round1_full_model"] = {
        "fit_games": int(len(fit_idx)),
        "fit_games_whose_record_is_in_training": int(sum(hashes[i] in train_hashes for i in fit_idx)),
        "val_games": int(len(val_idx)),
        "val_games_whose_record_is_in_training": int(sum(hashes[i] in train_hashes for i in val_idx)),
        "duplicate_hashes_total": int(sum(1 for h, s in owners.items() if len(s) > 1)),
    }
    # fit-pool question games specifically (the 22,835 used in feats/fit)
    fm = json.loads((WORK / "feats" / "fit" / "questions.json").read_text())
    keys = sorted({k for q in fm for k in q["keys"]})
    fq_idx = [offsets[int(k.split("-")[1])] + int(k.split("-")[2]) for k in keys]
    counts["round1_full_model"]["fit_question_games"] = len(fq_idx)
    counts["round1_full_model"]["fit_question_games_record_in_training"] = int(sum(hashes[i] in train_hashes for i in fq_idx))
    split = {"seed": SEED, "K1": sorted(K1), "K2": sorted(K2),
             "K1_by_class": {RANKS[c]: sum(1 for p in K1 if pl_rank[p] == c) for c in range(10)},
             "K2_by_class": {RANKS[c]: sum(1 for p in K2 if pl_rank[p] == c) for c in range(10)}}
    split["K1_sha256"] = hashlib.sha256(json.dumps(split["K1"]).encode()).hexdigest()
    split["K2_sha256"] = hashlib.sha256(json.dumps(split["K2"]).encode()).hexdigest()
    (WORK / "data" / "xfit_split.json").write_text(json.dumps(split) + "\n")
    np.savez(WORK / "data" / "xfit_allowed.npz", **allowed)
    out = {"counts": counts, "K1_players": len(K1), "K2_players": len(K2), "K1_sha256": split["K1_sha256"],
           "K2_sha256": split["K2_sha256"], "K1_by_class": split["K1_by_class"], "K2_by_class": split["K2_by_class"],
           "hash_check_vs_t2dense": {"checked": checked, "mismatch": mism}, "seconds": round(time.time() - t0, 1)}
    (WORK / "data" / "xfit_dups.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
