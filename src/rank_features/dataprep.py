"""Players, val questions, HD per game and the game table for HumanSL fine-tuning.

Runs under sbatch only. Reads the v2 store (moves) and the v1.1 CSVs (HD tag),
checks they agree row by row, rebuilds the T2-4 val split (seed 42) and writes
everything to <rank_work>/data. No SGF text is written.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402
from go_rank_v2.store import RANKS, GameStore  # noqa: E402

STORE = GP.path("t2_store")
FIT_NPZ = GP.path("t2_fit_npz")        # Task 2: questions of the 880 players held out for head fitting
T24_SCRIPT = GP.path("t2_val_script")  # Task 2: script that defines the 150 validation players
V11 = GP.path("train_csv_v11")
OUT = GP.path("rank_work") / "data"
FIT_SHA = "4f93a421cb944761a5863bb153ffe3f2a5a1829606d33c4f6305b188ad3c6d22"
VAL_SHA = "e3412b329fa1c3a8d799a947d6cf339a6ee1471b4c12d9b9c0bba689303fe977"
ROLE_TRAIN, ROLE_VAL, ROLE_FIT = 0, 1, 2


def sha_list(items) -> str:
    return hashlib.sha256(json.dumps(sorted(items)).encode()).hexdigest()


# --- copied verbatim from cursor-v2scale-20261107/train_excluded.py (T2-4) ---
def inventory(store):
    counts, ranks = {}, {}
    for file_idx, fs in enumerate(store.files):
        ok = np.asarray(fs.ok)
        players = np.asarray(fs.player_id)
        rank = np.asarray(fs.rank)
        for g in np.nonzero(ok)[0]:
            pid = str(players[g])
            counts[pid] = counts.get(pid, 0) + 1
            ranks.setdefault(pid, int(rank[g]))
    return counts, ranks


def choose_players(store, banned, seed, n_val=150, min_games=20):
    counts, ranks = inventory(store)
    eligible = [pid for pid, n in counts.items() if pid not in banned and n >= min_games]
    by_rank = {r: [] for r in range(10)}
    for pid in eligible:
        by_rank[ranks[pid]].append(pid)
    rng = random.Random(seed)
    val = []
    for r in range(10):
        pool = sorted(by_rank[r])
        rng.shuffle(pool)
        val.extend(pool[:15])
    if len(val) < n_val:
        rest = [pid for pid in sorted(eligible) if pid not in set(val)]
        rng.shuffle(rest)
        val.extend(rest[:n_val - len(val)])
    val = sorted(set(val))[:n_val]
    if len(val) < n_val:
        raise RuntimeError(f"only {len(val)} validation players")
    return set(val), counts, ranks


def split_games(store, banned, val):
    train, held = [], []
    for file_idx, fs in enumerate(store.files):
        ok = np.asarray(fs.ok)
        players = np.asarray(fs.player_id)
        for g in np.nonzero(ok)[0]:
            pid = str(players[g])
            if pid in banned:
                continue
            (held if pid in val else train).append((file_idx, int(g)))
    leaked = banned & {str(store.player(f, g)) for f, g in train}
    if leaked:
        raise RuntimeError(f"fit players leaked into training: {len(leaked)}")
    return train, held


def holdout_questions(store, held_games, val, ranks):
    by_player = {pid: [] for pid in val}
    for file_idx, g in held_games:
        by_player[store.player(file_idx, g)].append((file_idx, g))
    games, questions = {}, []
    for pid in sorted(val):
        lst = by_player[pid]
        if len(lst) < 20:
            continue
        for size, stratum in ((5, "5"), (10, "10"), (15, "15"), (20, "20")):
            slots = []
            for key in lst[:size]:
                slots.append(games.setdefault(key, len(games)))
            questions.append({
                "question_id": f"val-{pid}-{stratum}",
                "player_id": pid,
                "rank": RANKS[ranks[pid]],
                "stratum": stratum,
                "game_slots": slots,
            })
    order = [key for key, _ in sorted(games.items(), key=lambda kv: kv[1])]
    return questions, order
# --- end of copy ---


ROOT_RE = re.compile(r"^\s*\(\s*;([^;]*)")
HD_RE = re.compile(r"HD\[(\d+)\]")
SZ_RE = re.compile(r"SZ\[(\d+)\]")
MOVE_RE = re.compile(r";\s*([BW])\[")


def parse_v11(path: Path, fs) -> dict:
    """HD and alignment checks for one v1.1 CSV against its v2 store file."""
    csv.field_size_limit(1 << 30)
    n = fs.n
    hd = np.full(n, -1, np.int16)
    black_run = np.zeros(n, np.int16)
    mism = {"player": 0, "game": 0, "rank": 0, "color": 0, "moves": 0, "size": 0}
    rank_name = RANKS[int(np.asarray(fs.rank)[0])] if n else None
    move_off = np.asarray(fs.move_off)
    tb = np.asarray(fs.target_black)
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != ["player_id", "game_id", "rank", "color", "sgf_content"]:
            raise ValueError(f"unexpected header in {path.name}")
        i = -1
        for i, row in enumerate(reader):
            if i >= n:
                raise ValueError(f"{path.name}: more rows than store")
            pid, gid, rk, color, sgf = row
            if pid != str(fs.player_id[i]):
                mism["player"] += 1
            if gid != str(fs.game_id[i]):
                mism["game"] += 1
            if rk != rank_name:
                mism["rank"] += 1
            if (color == "B") != bool(tb[i]):
                mism["color"] += 1
            m = ROOT_RE.match(sgf)
            root = m.group(1) if m else ""
            h = HD_RE.search(root)
            hd[i] = int(h.group(1)) if h else -1
            s = SZ_RE.search(root)
            if not s or s.group(1) != "19":
                mism["size"] += 1
            movers = MOVE_RE.findall(sgf)
            if len(movers) != int(move_off[i + 1] - move_off[i]):
                mism["moves"] += 1
            run = 0
            for c in movers:
                if c != "B":
                    break
                run += 1
            black_run[i] = min(run, 32767)
        if i + 1 != n:
            raise ValueError(f"{path.name}: {i + 1} rows, store has {n}")
    return {"hd": hd, "black_run": black_run, "mismatch": mism}


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run under sbatch")
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    store = GameStore(STORE)
    with np.load(FIT_NPZ, allow_pickle=False) as z:
        banned = set(np.asarray(z["players"]).astype(str).tolist())
    fit_sha = sha_list(banned)
    if fit_sha != FIT_SHA or len(banned) != 880:
        raise SystemExit(f"fit pool sha mismatch {fit_sha}")
    val, counts, ranks = choose_players(store, banned, 42)
    val_sha = sha_list(val)
    if val_sha != VAL_SHA or len(val) != 150:
        raise SystemExit(f"val sha mismatch {val_sha}")
    if banned & val:
        raise SystemExit("val overlaps fit")
    train, held = split_games(store, banned, val)
    questions, qgames = holdout_questions(store, held, val, ranks)
    if (len(train), len(held), len(questions)) != (850062, 25255, 600):
        raise SystemExit(f"split counts differ from T2-4: {len(train)} {len(held)} {len(questions)}")
    print(json.dumps({"stage": "split", "train": len(train), "held": len(held), "questions": len(questions),
                      "seconds": round(time.time() - t0, 1)}), flush=True)

    tables = {k: [] for k in ("file_idx", "g", "rank", "target_black", "hd", "n_moves", "role", "ok", "black_run")}
    mismatch_total = {}
    for file_idx, fs in enumerate(store.files):
        name = store.manifest["files"][file_idx]["csv_name"]
        res = parse_v11(V11 / name, fs)
        for k, v in res["mismatch"].items():
            mismatch_total[k] = mismatch_total.get(k, 0) + v
        players = np.asarray(fs.player_id).astype(str)
        role = np.full(fs.n, ROLE_TRAIN, np.int8)
        role[np.isin(players, list(val))] = ROLE_VAL
        role[np.isin(players, list(banned))] = ROLE_FIT
        mo = np.asarray(fs.move_off)
        tables["file_idx"].append(np.full(fs.n, file_idx, np.int8))
        tables["g"].append(np.arange(fs.n, dtype=np.int32))
        tables["rank"].append(np.asarray(fs.rank).astype(np.int8))
        tables["target_black"].append(np.asarray(fs.target_black).astype(bool))
        tables["hd"].append(res["hd"])
        tables["n_moves"].append((mo[1:] - mo[:-1]).astype(np.int32))
        tables["role"].append(role)
        tables["ok"].append(np.asarray(fs.ok).astype(bool))
        tables["black_run"].append(res["black_run"])
        print(json.dumps({"stage": "csv", "file": name, "mismatch": res["mismatch"],
                          "seconds": round(time.time() - t0, 1)}), flush=True)
    if any(mismatch_total.values()):
        raise SystemExit(f"v1.1 / store mismatch: {mismatch_total}")
    arrays = {k: np.concatenate(v) for k, v in tables.items()}
    train_mask = (arrays["role"] == ROLE_TRAIN) & arrays["ok"]
    if int(train_mask.sum()) != len(train):
        raise SystemExit("train mask count differs from split")
    np.savez(OUT / "games.npz", **arrays)

    def hd_table(mask):
        out = {}
        for r in range(10):
            sel = mask & (arrays["rank"] == r)
            vals, cnt = np.unique(arrays["hd"][sel], return_counts=True)
            out[RANKS[r]] = {int(a): int(b) for a, b in zip(vals, cnt)}
        return out

    offsets = np.concatenate([[0], np.cumsum([fs.n for fs in store.files])]).astype(np.int64)
    usable = train_mask & np.isin(arrays["hd"], [0, 1])
    summary = {
        "fit_sha256": fit_sha, "val_sha256": val_sha, "fit_players": len(banned), "val_players": len(val),
        "train_games_all_hd": int(train_mask.sum()), "train_games_hd01": int(usable.sum()),
        "train_games_hd01_by_rank": {RANKS[r]: int((usable & (arrays["rank"] == r)).sum()) for r in range(10)},
        "train_hd_by_rank": hd_table(train_mask),
        "val_games_in_questions": len(qgames),
        "val_question_hd": {int(a): int(b) for a, b in zip(*np.unique(
            [int(arrays["hd"][offsets[f] + g]) for f, g in qgames], return_counts=True))},
        "hd2plus_black_run_median": float(np.median(arrays["black_run"][arrays["hd"] >= 2])) if (arrays["hd"] >= 2).any() else None,
        "hd01_black_run_max": int(arrays["black_run"][np.isin(arrays["hd"], [0, 1])].max()),
        "t24_script_sha256": hashlib.sha256(T24_SCRIPT.read_bytes()).hexdigest(),
        "store_manifest_sha256": hashlib.sha256((STORE / "store_manifest.json").read_bytes()).hexdigest(),
        "seconds": round(time.time() - t0, 1),
    }
    (OUT / "players.json").write_text(json.dumps({"fit_sha256": fit_sha, "val_sha256": val_sha,
                                                  "val_players": sorted(val), "fit_players": sorted(banned)}) + "\n")
    (OUT / "val_questions.json").write_text(json.dumps({"questions": questions,
                                                        "games": [[int(f), int(g)] for f, g in qgames]}) + "\n")
    (OUT / "dataprep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
