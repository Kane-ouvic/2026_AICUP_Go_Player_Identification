#!/usr/bin/env python3
"""xtask R1b: OPPONENT-move version of hsl_real2 (model M1 only, sharded over GPUs).

Original doc: xtask step 3 (compute node, .venv-baseline): fine-tuned HumanSL per-game class log-likelihoods
(sum over the target player's moves of the played-move log-prob under each of the 10 class
profiles) for the real pub2/priv2 games, with the cross-fit models X1 (M1) and X2 (M2).

Validation first: 200 expand games whose stored xfit features came from M1 are recomputed with
the same code path and compared with the stored per-game sums.
Imports the hslft code read-only; writes only to --out.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402
import kgfeat as K  # noqa: E402,F401
import hsl_model as H  # noqa: E402
import infer_feats as IF  # noqa: E402

HWORK = GP.path("rank_work")
MODELS = {"M1": (HWORK / "runs/X1/model_step011432.pt", "c41ad778ad043cb49e64372b4f21698f353411bdcffcf8a6391b4041cd49d7da")}
XFIT = HWORK / "feats_xfit"
TESTS = GP.path("tests_all")
TRAIN = GP.path("train_csv_v11")
CLASSES = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
HD_RE = re.compile(r"HD\[(\d+)\]")
B = 512


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def featurize_target(game):
    """IF.featurize restricted to the target player's positions (same inputs, fewer positions)."""
    rec = IF.encode_sgf(game["src"][1])
    moves = np.asarray(rec.moves)
    movers = np.asarray(rec.movers, bool)
    komi = 6.5 if game["hd"] == 0 else 0.5
    idx = [i for i in range(len(moves)) if bool(movers[i]) != bool(game["target_black"])]
    binp, glob, mv, pb = K.GameReplay(moves, movers, komi).inputs(idx)
    return game["key"], {"bin": K.pack_bin(binp), "glob": glob, "move": mv.astype(np.int64), "pla_black": pb}


def game_of(key, sgf, color):
    h = HD_RE.search(sgf.split(";")[1] if ";" in sgf else sgf)
    return {"key": key, "src": ("sgf", sgf), "hd": int(h.group(1)) if h else 0, "target_black": color == "B"}


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run inside Slurm")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    csv.field_size_limit(1 << 30)
    # ------------------------------------------------------------ real games
    games = []
    for pool, tag in (("pub2", "public"), ("priv2", "private")):
        with (TESTS / f"player_identification_candidates2_{tag}.csv").open(newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                games.append(game_of(f"{pool}|c:{r['game_id']}", r["sgf_content"], r["color"].strip().upper()))
        with (TESTS / f"player_identification_test2_{tag}.csv").open(newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                for i in range(int(r["num_games"])):
                    games.append(game_of(f"{pool}|q:{r['question_id']}:{i}", r[f"sgf_{i + 1}"],
                                         r[f"color_{i + 1}"].strip().upper()))
    # ------------------------------------------------------------ validation games (stored M1 features)
    he = np.load(args.build / "hsl_eval.npz")
    rng = np.random.default_rng(5)
    cand = [k for k in he["keys"].tolist()]
    rng.shuffle(cand)
    dense = {}
    for g in ("expand", "expand2", "expand3", "expand4"):
        for e in json.loads((GP.path("rank_groups") / g / "index/games.json").read_text()):
            _tr, fi, ri = e["game_key"].split("-")
            dense[f"tr:train_{CLASSES[int(fi)]}.csv:{int(ri) - 1}"] = (g, e["game_key"], e["target_color"])
    val_keys, stored = [], {}
    for k in cand:
        g, dk, col = dense[k]
        with np.load(XFIT / g / f"{dk}.npz") as z:
            if str(z["source"]) != "M1":
                continue
            t = ~z["is_target"]
            stored[k] = z["logp"][t].astype(np.float64).sum(0)
        val_keys.append(k)
        if len(val_keys) == 200:
            break
    want = {}
    for k in val_keys:
        _tr, fname, o = k.split(":")
        want.setdefault(fname, set()).add(int(o))
    for fname, ords in want.items():
        with (TRAIN / fname).open(newline="", encoding="utf-8-sig") as fh:
            for o, r in enumerate(csv.DictReader(fh), 1):
                if o in ords:
                    k = f"tr:{fname}:{o}"
                    games.append(game_of("val|" + k, r["sgf_content"], r["color"].strip().upper()))
    real_g = [g for g in games if not g["key"].startswith("val|")][args.shard::args.shards]
    val_g = [g for g in games if g["key"].startswith("val|")] if args.shard == 0 else []
    games = real_g + val_g
    log(f"shard {args.shard}/{args.shards}: games {len(games)} (validation {len(val_g)})")

    # ------------------------------------------------------------ featurize (fork before CUDA)
    with mp.get_context("fork").Pool(args.workers) as pool:
        feats = dict(pool.imap(featurize_target, games, chunksize=8))
    tgt = {g["key"]: g["target_black"] for g in games}
    log(f"featurized in {time.time() - t0:.0f}s")
    dev = torch.device("cuda")
    state, _ = H.read_checkpoint(verify=True)
    results = {}
    for tag, (path, sha) in MODELS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise SystemExit(f"{tag} checkpoint sha256 mismatch")
        model = H.build_model(state, "model")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        model = model.to(dev).eval()
        meta = torch.from_numpy(H.meta_table(ck["mapping"])).to(dev)
        meta_rep = meta.repeat_interleave(B, dim=0)

        def run_chunk(xb_np, gb_np, mv_np):
            n_real = len(mv_np)
            pad = B - n_real
            if pad:
                xb_np = np.concatenate([xb_np, np.zeros((pad,) + xb_np.shape[1:], xb_np.dtype)])
                gb_np = np.concatenate([gb_np, np.zeros((pad,) + gb_np.shape[1:], gb_np.dtype)])
                mv_np = np.concatenate([mv_np, np.full(pad, 361, mv_np.dtype)])
            xb = H.unpack_bits_torch(torch.from_numpy(xb_np).to(dev, non_blocking=True))
            xb[n_real:, 0] = 1.0
            gb = torch.from_numpy(gb_np).to(dev, non_blocking=True)
            mv = torch.from_numpy(mv_np).to(dev, non_blocking=True)
            legal = H.legal_mask_torch(xb).repeat(10, 1)
            xr, gr, mr = xb.repeat(10, 1, 1, 1), gb.repeat(10, 1), mv.repeat(10)
            with torch.no_grad():
                for dt in (torch.float16, torch.bfloat16):
                    with torch.autocast("cuda", dtype=dt):
                        logits = H.policy_forward(model, xr, gr, meta_rep)[:, H.POLICY_MAIN]
                    lp = H.masked_log_softmax(logits, legal).gather(1, mr.view(-1, 1)).squeeze(1).view(10, B)[:, :n_real]
                    if torch.isfinite(lp).all():
                        break
            return lp.t().float().cpu().numpy()

        keys = list(feats)
        sel = {k: np.nonzero(feats[k]["pla_black"] != tgt[k])[0] for k in keys}
        xb = np.concatenate([feats[k]["bin"][sel[k]] for k in keys])
        gb = np.concatenate([feats[k]["glob"][sel[k]] for k in keys])
        mv = np.concatenate([feats[k]["move"][sel[k]] for k in keys])
        t1 = time.time()
        lp = np.concatenate([run_chunk(xb[s:s + B], gb[s:s + B], mv[s:s + B]) for s in range(0, len(mv), B)])
        offs = np.cumsum([0] + [len(sel[k]) for k in keys])
        ll = np.stack([lp[offs[i]:offs[i + 1]].astype(np.float64).sum(0) for i in range(len(keys))])
        results[tag] = dict(zip(keys, ll))
        results["n"] = {k: len(sel[k]) for k in keys}
        log(f"{tag}: {len(mv)} target positions in {time.time() - t1:.0f}s")
        rk = [g["key"] for g in games if not g["key"].startswith("val|")]
        np.savez(out / f"hsl_opp_{tag.lower()}_shard{args.shard}.npz", keys=np.array(rk), ll=np.stack([results[tag][k] for k in rk]),
                 n=np.array([results["n"][k] for k in rk]))
        del model
        torch.cuda.empty_cache()
    if args.shard != 0:
        log("done", time.time() - t0)
        return
    # ------------------------------------------------------------ validation report
    d = np.array([results["M1"]["val|" + k] - stored[k] for k in val_keys])
    rel = np.abs(d).max(1) / np.maximum(np.abs(np.array([stored[k] for k in val_keys])).max(1), 1e-9)
    cen = lambda v: v - v.mean(-1, keepdims=True)  # noqa: E731
    dc = np.array([cen(results["M1"]["val|" + k]) - cen(stored[k]) for k in val_keys])
    argmax_same = float(np.mean([np.argmax(results["M1"]["val|" + k]) == np.argmax(stored[k]) for k in val_keys]))
    val = {"games": len(val_keys), "abs_diff_q": np.quantile(np.abs(d), [.5, .95, 1]).tolist(),
           "rel_maxdiff_q": np.quantile(rel, [.5, .95, 1]).tolist(),
           "centred_abs_diff_q": np.quantile(np.abs(dc), [.5, .95, 1]).tolist(), "argmax_same": argmax_same}
    log("validation", json.dumps(val))
    (out / "hsl_opp_validation.json").write_text(json.dumps({"validation": val, "games": len(games),
                                                   "wall": time.time() - t0}, indent=1) + "\n")
    log("done", time.time() - t0)


if __name__ == "__main__":
    main()
