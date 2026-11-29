"""Stage 3: per-move 10-class played-move log-probs for the fit pool (4,567 q) and the test set (800 q).

Every move of every game, both colours, passes included (as T2-2). Identity symmetry, fp16 autocast,
legal-move mask. One file per game, T2-2 style: <group>/<key>.npz with
  turn, mover ('B'/'W'), gtp, is_target, logp (n,10) float32, classes, profiles, hd, komi
plus <group>/questions.json. Fit keys "fit-<file_idx>-<g>" (same as T2-2), test keys
"test-<question_id>-<k>".

torchrun --standalone --nproc_per_node=G infer_feats.py --group fit|test --model PATH|orig --out DIR
"""
from __future__ import annotations

import argparse
import csv
import gzip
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
import kgfeat as K  # noqa: E402
import hsl_model as H  # noqa: E402

from go_rank_v2.store import GameStore  # noqa: E402
from go_rank_v2.encode import encode_sgf  # noqa: E402

STORE = GP.path("t2_store")
WORK = GP.path("rank_work")
FIT_MAP = GP.path("t2_fit_map")
TESTS = GP.path("t2_tests")
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
COLS = "ABCDEFGHJKLMNOPQRST"
HD_RE = re.compile(r"HD\[(\d+)\]")

_store = None


def gtp_of(m: int) -> str:
    if int(m) == K.PASS:
        return "pass"
    row, col = divmod(int(m), 19)
    return f"{COLS[col]}{row + 1}"


def fit_games():
    rows = json.loads(gzip.open(FIT_MAP, "rb").read())
    games_tab = np.load(WORK / "data" / "games.npz")
    store = GameStore(STORE)
    offsets = np.concatenate([[0], np.cumsum([fs.n for fs in store.files])])
    games, questions, seen = [], [], set()
    for i, row in enumerate(rows):
        keys = []
        for src in row["sources"]:
            f = int(src["file_idx"])
            g = store.game_index(f, int(src["row_idx"]))
            key = f"fit-{f}-{g}"
            keys.append(key)
            if key not in seen:
                seen.add(key)
                hd = int(games_tab["hd"][offsets[f] + g])
                games.append({"key": key, "src": ("store", f, g), "hd": hd,
                              "target_black": bool(store.target_black(f, g))})
        questions.append({"index": i, "question_id": row["question_id"], "oof_index": row.get("oof_index"),
                          "keys": keys})
    return games, questions


def test_games():
    csv.field_size_limit(1 << 30)
    games, questions = [], []
    order = [r.split(",")[0] for r in (TESTS / "sample_submission_rank.csv").read_text().split()[1:]]
    by_id = {}
    for name in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        with open(TESTS / name, newline="") as f:
            for row in csv.DictReader(f):
                by_id[row["question_id"]] = row
    if sorted(by_id) != sorted(order):
        raise SystemExit("test ids differ from sample submission")
    for qid in order:
        row = by_id[qid]
        n = int(row["num_games"])
        keys, colors = [], []
        for k in range(1, n + 1):
            sgf = row[f"sgf_{k}"]
            color = row[f"color_{k}"]
            if color not in ("B", "W") or not sgf:
                raise SystemExit(f"bad test game {qid} {k}")
            h = HD_RE.search(sgf.split(";")[1] if ";" in sgf else sgf)
            hd = int(h.group(1)) if h else 0
            key = f"test-{qid}-{k:02d}"
            games.append({"key": key, "src": ("sgf", sgf), "hd": hd, "target_black": color == "B"})
            keys.append(key)
            colors.append(color)
        questions.append({"question_id": qid, "keys": keys, "colors": colors})
    return games, questions


def featurize(game):
    """Worker: KataGo inputs for every move of one game."""
    global _store
    src = game["src"]
    if src[0] == "store":
        if _store is None:
            _store = GameStore(STORE)
        rec = _store.record(src[1], src[2])
    else:
        rec = encode_sgf(src[1])
    moves = np.asarray(rec.moves)
    movers = np.asarray(rec.movers, bool)
    komi = 6.5 if game["hd"] == 0 else 0.5
    binp, glob, mv, pb = K.GameReplay(moves, movers, komi).inputs(range(len(moves)))
    return game["key"], {"bin": K.pack_bin(binp), "glob": glob, "move": mv.astype(np.int64), "pla_black": pb,
                         "store_moves": moves, "komi": komi}


def main():
    import torch
    import torch.distributed as dist
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("fit", "test"), required=True)
    ap.add_argument("--model", required=True, help="model_step*.pt from train_ft.py, or 'orig'")
    ap.add_argument("--which", default="model")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--batch", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    pool = mp.get_context("fork").Pool(args.workers)  # fork before any CUDA / NCCL initialisation
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        import datetime as _dt
        dist.init_process_group("nccl", timeout=_dt.timedelta(hours=3))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    games, questions = fit_games() if args.group == "fit" else test_games()
    if args.limit:
        games = games[:args.limit]
    out_dir = args.out / args.group
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping = json.loads((WORK / "data" / "mapping.json").read_text())["mapping"]
    state, mode = H.read_checkpoint(verify=(rank == 0))
    model = H.build_model(state, args.which)
    del state
    model_sha = "orig"
    if args.model != "orig":
        ck = torch.load(args.model, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        mapping = ck.get("mapping", mapping)
        model_sha = hashlib.sha256(Path(args.model).read_bytes()).hexdigest()
    model = model.to(dev).eval()
    meta = torch.from_numpy(H.meta_table(mapping)).to(dev)
    mine = [g for i, g in enumerate(games) if i % world == rank and not (out_dir / f"{g['key']}.npz").exists()]
    info = {g["key"]: g for g in games}
    if rank == 0:
        print(json.dumps({"group": args.group, "games": len(games), "todo_rank0": len(mine), "model": args.model,
                          "mapping": mapping}), flush=True)
    fallbacks = [0]
    pending = []   # (key, feats, start, n) awaiting GPU
    buf_bin, buf_glob, buf_move = [], [], []
    done = 0

    def flush(final=False):
        nonlocal pending, buf_bin, buf_glob, buf_move, done
        if not pending:
            return
        tot = sum(p[3] for p in pending)
        if tot < args.batch and not final:
            return
        xb_all = np.concatenate(buf_bin)
        gb_all = np.concatenate(buf_glob)
        mv_all = np.concatenate(buf_move)
        outs = np.zeros((len(mv_all), 10), np.float32)
        with torch.no_grad():
            for s in range(0, len(mv_all), args.batch):
                n_real = min(args.batch, len(mv_all) - s)
                pad = args.batch - n_real  # fixed batch shape keeps cudnn autotuning to one shape
                xb_np, gb_np, mv_np = xb_all[s:s + n_real], gb_all[s:s + n_real], mv_all[s:s + n_real]
                if pad:
                    xb_np = np.concatenate([xb_np, np.zeros((pad,) + xb_np.shape[1:], xb_np.dtype)])
                    gb_np = np.concatenate([gb_np, np.zeros((pad,) + gb_np.shape[1:], gb_np.dtype)])
                    mv_np = np.concatenate([mv_np, np.full(pad, 361, mv_np.dtype)])
                xb = H.unpack_bits_torch(torch.from_numpy(xb_np).to(dev))
                xb[n_real:, 0] = 1.0  # padded rows: on-board plane only
                gb = torch.from_numpy(gb_np).to(dev)
                mv = torch.from_numpy(mv_np).to(dev)
                legal = H.legal_mask_torch(xb)
                for c in range(10):
                    with torch.autocast("cuda", dtype=torch.float16):  # fp16 as validated by the gate
                        logits = H.policy_forward(model, xb, gb, meta[c].expand(xb.shape[0], -1))[:, H.POLICY_MAIN]
                    lp = H.masked_log_softmax(logits, legal).gather(1, mv.view(-1, 1)).squeeze(1)
                    if not torch.isfinite(lp[:n_real]).all():  # fp16 overflow guard -> bf16 for this batch
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = H.policy_forward(model, xb, gb, meta[c].expand(xb.shape[0], -1))[:, H.POLICY_MAIN]
                        lp = H.masked_log_softmax(logits, legal).gather(1, mv.view(-1, 1)).squeeze(1)
                        fallbacks[0] += 1
                    outs[s:s + n_real, c] = lp[:n_real].float().cpu().numpy()
        for key, feats, start, n in pending:
            g = info[key]
            moves = feats["store_moves"]
            mover = np.where(feats["pla_black"], "B", "W")
            is_target = feats["pla_black"] == g["target_black"]
            path = out_dir / f"{key}.npz"
            tmp = out_dir / f".{key}.partial.npz"
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, turn=np.arange(n, dtype=np.int16), mover=mover,
                                    gtp=np.asarray([gtp_of(m) for m in moves]), is_target=is_target,
                                    logp=outs[start:start + n], classes=np.asarray(RANKS),
                                    profiles=np.asarray(mapping), hd=np.int16(g["hd"]), komi=np.float32(feats["komi"]))
            tmp.replace(path)
            done += 1
        pending, buf_bin, buf_glob, buf_move = [], [], [], []

    offset = 0
    with pool:
        for key, feats in pool.imap(featurize, mine, chunksize=2):
            n = len(feats["move"])
            pending.append((key, feats, offset, n))
            buf_bin.append(feats["bin"])
            buf_glob.append(feats["glob"])
            buf_move.append(feats["move"])
            offset += n
            if sum(p[3] for p in pending) >= 4 * args.batch:
                flush(final=True)
                offset = 0
                if rank == 0 and done % 200 < 10:
                    print(json.dumps({"rank0_done": done, "of": len(mine), "sec": round(time.time() - t0, 1)}), flush=True)
        flush(final=True)
    if world > 1:
        dist.barrier()
    if rank == 0:
        missing = [g["key"] for g in games if not (out_dir / f"{g['key']}.npz").exists()]
        (out_dir / "questions.json").write_text(json.dumps(questions) + "\n")
        manifest = {"group": args.group, "games": len(games), "questions": len(questions), "missing": len(missing),
                    "model": args.model, "model_sha256": model_sha, "base_ckpt_sha256": H.CKPT_SHA256,
                    "which": args.which, "mapping": mapping, "classes": list(RANKS), "seconds": round(time.time() - t0, 1),
                    "fp16_fallback_batches_rank0": fallbacks[0], "precision": "fp16 autocast (bf16 fallback on overflow)",
                    "format": "T2-2 style per-game npz; logp[:, c] = log p(played move | class c), all moves both colours"}
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
