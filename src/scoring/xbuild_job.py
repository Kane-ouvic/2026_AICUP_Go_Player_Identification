#!/usr/bin/env python3
"""xtask step 1 (compute node): build the meta-val evaluation pools that mirror pub2/priv2, collect
HumanSL xfit per-game class log-likelihoods, and embed eval + real new-set games with the P4 models.

Outputs in --out: pools.json, hsl_eval.npz, hsl_fit.npz (R1 head fitting, meta-train expand players),
emb.npz (keys, valid, <model>_sym0 / <model>_tta float16 for E3b E4b E5b E6b E7b), real_sets.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gc
import hashlib
import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402

TRAIN_DIR = GP.path("train_csv_v11")
CLASSES = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")

DENSE = GP.path("rank_groups")
XFIT = GP.path("rank_work") / "feats_xfit"
INDEX = GP.path("index_db")
TESTS = GP.path("tests_all")
P4_RECIPE = GP.REPO / "configs" / "recipes" / "p4_old_pools.json"
GROUPS = ("expand", "expand2", "expand3", "expand4")
SEED = 20261113
SOURCE_CAP = 30
SIZES = (1, 2, 3, 5)
N_CAND, N_Q = 600, 400
POOLS = (("D1", 8), ("D2", 4))
N_HEAD_PLAYERS = 1500
HEAD_GAMES = 20


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def hsl_game(path):
    with np.load(path, allow_pickle=False) as z:
        t = z["is_target"]
        ll = z["logp"][t].astype(np.float64).sum(0)
        return ll.astype(np.float32), int(t.sum())


def read_rows(args):
    fname, want = args
    out = {}
    with (TRAIN_DIR / fname).open(newline="", encoding="utf-8-sig") as fh:
        for ordinal, row in enumerate(csv.DictReader(fh), 1):
            if ordinal in want:
                out[ordinal] = (row["sgf_content"], row["color"].strip().upper(), row["player_id"])
    return fname, out


def build_pool(design, rng, players, source):
    cands = [players[int(i)] for i in rng.choice(len(players), size=N_CAND, replace=False)]
    games = {}
    left = {}
    for p in cands:
        src = source[p]
        perm = rng.permutation(len(src))
        games[p] = [src[int(i)] for i in perm[:10]]
        left[p] = [src[int(i)] for i in perm[10:]]
    sizes = np.repeat(SIZES, N_Q // len(SIZES))
    rng.shuffle(sizes)
    questions = []
    if design == "D1":
        for k in sizes:
            ok = [p for p in cands if len(left[p]) >= k]
            p = ok[int(rng.integers(len(ok)))]
            questions.append({"player": p, "k": int(k), "games": left[p][:k]})
            left[p] = left[p][k:]
    else:
        order = np.argsort(-sizes, kind="stable")
        used = set()
        q_tmp = [None] * len(sizes)
        for i in order:
            k = int(sizes[i])
            ok = [p for p in cands if p not in used and len(left[p]) >= k]
            p = ok[int(rng.integers(len(ok)))]
            used.add(p)
            q_tmp[i] = {"player": p, "k": k, "games": left[p][:k]}
        questions = q_tmp
    return {"design": design, "candidates": [{"player": p, "games": games[p]} for p in cands], "questions": questions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run inside Slurm")
    t0 = time.time()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    with closing(sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)) as con:
        split = dict(con.execute("SELECT player_id, split FROM players"))
    # ------------------------------------------------------------ covered games per player (expand1-4)
    info = {}
    by_player = defaultdict(list)
    for g in GROUPS:
        for e in json.loads((DENSE / g / "index" / "games.json").read_text()):
            key = e["game_key"]
            _tr, fi, ri = key.split("-")
            gk = f"tr:train_{CLASSES[int(fi)]}.csv:{int(ri) - 1}"
            info[gk] = {"group": g, "dense_key": key, "color": e["target_color"], "label": int(e["label"]),
                        "player": e["player_id"], "hd": int(e["hd"])}
            by_player[e["player_id"]].append(gk)
    have = {}
    for g in GROUPS:
        for f in os.listdir(XFIT / g):
            if f.endswith(".npz"):
                have[f[:-4]] = g
    for gk in list(info):
        if have.get(info[gk]["dense_key"]) != info[gk]["group"]:
            info.pop(gk)
    for p in list(by_player):
        by_player[p] = sorted(gk for gk in set(by_player[p]) if gk in info)
    val_players = sorted(p for p, gs in by_player.items() if split.get(p) == "val" and len(gs) >= 10)
    source = {}
    for p in val_players:
        gs = by_player[p]
        source[p] = [gs[int(i)] for i in sorted(rng.permutation(len(gs))[:SOURCE_CAP])]
    label_of = {p: info[by_player[p][0]]["label"] for p in by_player if by_player[p]}
    log(f"val players eligible {len(val_players)}; covered games {len(info)}")
    pools = []
    for design, n in POOLS:
        for i in range(n):
            pools.append(dict(build_pool(design, rng, val_players, source), name=f"{design}-{i}"))
    meta = {"val_players_eligible": len(val_players), "source_cap": SOURCE_CAP,
            "pools": {p["name"]: {"questions_by_k": dict(Counter(q["k"] for q in p["questions"])),
                                  "distinct_question_players": len({q["player"] for q in p["questions"]}),
                                  "candidates_without_question": int(N_CAND - len({q["player"] for q in p["questions"]}))}
                      for p in pools}}
    log("pools", json.dumps(meta))
    eval_games = sorted({g for p in pools for c in p["candidates"] for g in c["games"]} |
                        {g for p in pools for q in p["questions"] for g in q["games"]})
    # ------------------------------------------------------------ R1 head-fitting players (meta-train, not in eval)
    tr_players = sorted(p for p, gs in by_player.items() if split.get(p) == "train" and len(gs) >= HEAD_GAMES)
    head_players = [tr_players[int(i)] for i in rng.choice(len(tr_players), size=N_HEAD_PLAYERS, replace=False)]
    head_games = {p: [by_player[p][int(i)] for i in rng.choice(len(by_player[p]), size=HEAD_GAMES, replace=False)]
                  for p in head_players}
    # ------------------------------------------------------------ HumanSL per-game class log-likelihoods
    need = eval_games + [g for p in head_players for g in head_games[p]]
    with cf.ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda gk: hsl_game(XFIT / info[gk]["group"] / f"{info[gk]['dense_key']}.npz"), need))
    hsl = dict(zip(need, res))
    np.savez(out / "hsl_eval.npz", keys=np.array(eval_games), ll=np.stack([hsl[g][0] for g in eval_games]),
             n=np.array([hsl[g][1] for g in eval_games]))
    hk = [g for p in head_players for g in head_games[p]]
    np.savez(out / "hsl_fit.npz", keys=np.array(hk), player=np.array([info[g]["player"] for g in hk]),
             label=np.array([info[g]["label"] for g in hk]), ll=np.stack([hsl[g][0] for g in hk]),
             n=np.array([hsl[g][1] for g in hk]))
    log(f"hsl features: eval {len(eval_games)} games, head {len(hk)} games")
    for p in pools:
        for c in p["candidates"]:
            c["label"] = label_of[c["player"]]
            c["colors"] = [info[g]["color"] for g in c["games"]]
        for qq in p["questions"]:
            qq["label"] = label_of[qq["player"]]
            qq["colors"] = [info[g]["color"] for g in qq["games"]]
    (out / "pools.json").write_text(json.dumps({"meta": meta, "pools": pools}) + "\n")

    # ------------------------------------------------------------ SGF contents
    want = defaultdict(set)
    for gk in eval_games:
        _tr, fname, o = gk.split(":")
        want[fname].add(int(o))
    with get_context("spawn").Pool(len(want)) as pool:
        parts = dict(pool.map(read_rows, sorted(want.items())))
    jobs = []
    bad = 0
    for gk in eval_games:
        _tr, fname, o = gk.split(":")
        sg, col, pid = parts[fname][int(o)]
        if pid != info[gk]["player"] or col != info[gk]["color"]:
            bad += 1
        jobs.append((gk, sg, col, "legacy"))
    if bad:
        raise SystemExit(f"{bad} eval games disagree with the dense index")
    del parts
    real = {}
    for pool_name, tag in (("pub2", "public"), ("priv2", "private")):
        with (TESTS / f"player_identification_candidates2_{tag}.csv").open(newline="", encoding="utf-8-sig") as fh:
            cands = list(csv.DictReader(fh))
        with (TESTS / f"player_identification_test2_{tag}.csv").open(newline="", encoding="utf-8-sig") as fh:
            qs = list(csv.DictReader(fh))
        rc = defaultdict(list)
        for r in cands:
            key = f"{pool_name}|c:{r['game_id']}"
            rc[r["player_id"]].append((key, r["color"].strip().upper()))
            jobs.append((key, r["sgf_content"], r["color"].strip().upper(), "legacy"))
        rq = []
        for r in qs:
            k = int(r["num_games"])
            gl = []
            for i in range(k):
                key = f"{pool_name}|q:{r['question_id']}:{i}"
                col = r[f"color_{i + 1}"].strip().upper()
                gl.append((key, col))
                jobs.append((key, r[f"sgf_{i + 1}"], col, "legacy"))
            rq.append({"qid": r["question_id"], "k": k, "games": [g for g, _c in gl], "colors": [c for _g, c in gl]})
        real[pool_name] = {"candidates": [{"player": p, "games": [g for g, _c in v], "colors": [c for _g, c in v]}
                                          for p, v in sorted(rc.items())], "questions": rq}
    (out / "real_sets.json").write_text(json.dumps(real) + "\n")
    log(f"jobs {len(jobs)} (eval {len(eval_games)}, real {len(jobs) - len(eval_games)})")

    # ------------------------------------------------------------ embed with the P4 models
    import torch
    t1core = __import__("t1core")
    log("t1core", t1core.__file__)
    rb = P4_RECIPE.read_bytes()
    recipe = json.loads(rb)
    replayed = t1core.replay_all(jobs, args.workers, chunksize=256)
    errors = Counter(r[2] for r in replayed if r[1] is None)
    del jobs
    gc.collect()
    gc.freeze()
    device = torch.device("cuda")
    models = [(m["name"], t1core.load_model(m["run_dir"], m["checkpoint"], m["sha256"], device)[0]) for m in recipe["models"]]
    model_syms = {m["name"]: (0,) for m in recipe["models"] if m.get("embedding") == "sym0"}
    embs, _sk, stats = t1core.embed_replayed(
        replayed, models, device, syms=tuple(recipe["syms"]), max_moves=recipe["max_moves"],
        batch_games=recipe["batch_games"], chunk_games=recipe["chunk_games"], loader_workers=max(1, args.workers - 2),
        progress_label="embed", progress_every=10000, log=lambda *a, **k: log(*a), length_sorted=True,
        model_syms=model_syms)
    arrays = {"keys": np.array([r[0] for r in replayed]), "valid": embs[models[0][0]]["valid"]}
    for name, _m in models:
        arrays[f"{name}_sym0"] = embs[name]["sym0"].astype(np.float16)
        if name not in model_syms:
            arrays[f"{name}_tta"] = embs[name]["tta"].astype(np.float16)
    np.savez(out / "emb.partial.npz", **arrays)
    os.replace(out / "emb.partial.npz", out / "emb.npz")
    log("done", json.dumps({"replay_errors": dict(errors), "embed_seconds": stats["embed_seconds"],
                            "model_syms": stats.get("model_syms"), "wall": time.time() - t0}))


if __name__ == "__main__":
    main()
