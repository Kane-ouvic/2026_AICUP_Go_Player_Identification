"""Round 2 staging inference: one cross-fit model (M1 or M2) on the games of one group that need it.

Group games:
  test / fit         : all games (same keys as feats/: test-<qid>-<k>, fit-<file_idx>-<g>)
  expand, expand2, … : t2-dense index (keys tr-<file_idx>-<row_idx>); K1 players -> M2, K2 players -> M1,
                       val players -> both (averaged at merge); fit / unknown players -> error.
Writes <stage>/<group>/<tag>/<key>.npz (logp float32 (n,10), store moves, movers, is_target, hd, komi)
and <stage>/<group>/<tag>/_done.json. Classes are stacked into one forward (10 x B rows), fp16 autocast,
fixed batch shape, npz writing in a thread pool.

torchrun --standalone --nproc_per_node=G infer_xfit.py --group expand --tag M1 --model runs/X1/model_stepN.pt
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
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
import hsl_model as H  # noqa: E402
import infer_feats as IF  # noqa: E402  (fit_games / test_games / featurize)

WORK = GP.path("rank_work")
DENSE = GP.path("rank_groups")
STAGE = WORK / "feats_xfit_stage"


def group_games(group: str, tag: str):
    """List of game dicts {key, src, hd, target_black, player_id, label, need} for this tag."""
    split = json.loads((WORK / "data" / "xfit_split.json").read_text())
    K1, K2 = set(split["K1"]), set(split["K2"])
    players = json.loads((WORK / "data" / "players.json").read_text())
    val, fit = set(players["val_players"]), set(players["fit_players"])
    if group in ("fit", "test"):
        games, _ = IF.fit_games() if group == "fit" else IF.test_games()
        for g in games:
            g["need"] = ("M1", "M2")
        return games
    entries = json.loads((DENSE / group / "index" / "games.json").read_text())
    out = []
    for e in entries:
        p = e["player_id"]
        if p in K1:
            need = ("M2",)
        elif p in K2:
            need = ("M1",)
        elif p in val:
            need = ("M1", "M2")
        else:
            raise SystemExit(f"{group}: player outside K1/K2/val ({'fit' if p in fit else 'unknown'})")
        f, row = int(e["file_idx"]), int(e["row_idx"])
        out.append({"key": e["game_key"], "src": ("store", f, row - 2), "hd": int(e["hd"]),
                    "target_black": e["target_color"] == "B", "player_id": p, "label": int(e["label"]),
                    "need": need, "komi_dense": float(e["komi"])})
    return out


def save_stage(path: Path, logp, feats, game):
    tmp = path.with_name("." + path.name + ".partial")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, logp=logp.astype(np.float32), moves=np.asarray(feats["store_moves"], np.int16),
                            mover_black=feats["pla_black"], is_target=feats["pla_black"] == game["target_black"],
                            hd=np.int16(game["hd"]), komi=np.float32(feats["komi"]))
    tmp.replace(path)


def main():
    import torch
    import torch.distributed as dist
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--tag", choices=("M1", "M2"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=512, help="positions per forward (x10 classes)")
    args = ap.parse_args()
    pool = mp.get_context("fork").Pool(args.workers)  # fork before CUDA / NCCL
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        import datetime as _dt
        dist.init_process_group("nccl", timeout=_dt.timedelta(hours=4))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    games = [g for g in group_games(args.group, args.tag) if args.tag in g["need"]]
    _GAME.update({g["key"]: g for g in games})
    out_dir = STAGE / args.group / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    state, _ = H.read_checkpoint(verify=(rank == 0))
    model = H.build_model(state, "model")
    del state
    ck = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    mapping = ck["mapping"]
    model = model.to(dev).eval()
    meta = torch.from_numpy(H.meta_table(mapping)).to(dev)            # (10,192)
    B = args.chunk
    meta_rep = meta.repeat_interleave(B, dim=0)                       # (10B,192), class-major blocks
    mine = [g for i, g in enumerate(games) if i % world == rank and not (out_dir / f"{g['key']}.npz").exists()]
    if rank == 0:
        print(json.dumps({"group": args.group, "tag": args.tag, "games": len(games), "todo_rank0": len(mine),
                          "model": args.model}), flush=True)
    writer = cf.ThreadPoolExecutor(4)
    futures = []
    fallbacks = 0

    def run_chunk(xb_np, gb_np, mv_np):
        nonlocal fallbacks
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
                fallbacks += 1
        return lp.t().float().cpu().numpy()                             # (n_real, 10)

    buf, done = [], 0
    with pool:
        for key, feats in pool.imap(IF.featurize, mine, chunksize=2):
            buf.append((key, feats))
            if sum(len(f["move"]) for _, f in buf) < 6 * B:
                continue
            done += flush(buf, B, run_chunk, out_dir, writer, futures)
            buf = []
            if rank == 0 and done % 500 < 20:
                print(json.dumps({"rank0_done": done, "of": len(mine), "sec": round(time.time() - t0, 1)}), flush=True)
        if buf:
            done += flush(buf, B, run_chunk, out_dir, writer, futures)
    for fu in futures:
        fu.result()
    writer.shutdown()
    if world > 1:
        dist.barrier()
    if rank == 0:
        missing = [g["key"] for g in games if not (out_dir / f"{g['key']}.npz").exists()]
        info = {"group": args.group, "tag": args.tag, "games": len(games), "missing": len(missing),
                "model": args.model, "model_sha256": hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
                "mapping": mapping, "fp16_fallback_chunks_rank0": fallbacks, "seconds": round(time.time() - t0, 1),
                "job_id": os.environ.get("SLURM_JOB_ID")}
        if missing:
            raise SystemExit(f"missing staging files: {len(missing)}")
        (out_dir / "_done.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps(info), flush=True)
    if world > 1:
        dist.destroy_process_group()


_GAME = {}   # key -> game dict, filled in main()


def flush(buf, B, run_chunk, out_dir, writer, futures):
    xb = np.concatenate([f["bin"] for _, f in buf])
    gb = np.concatenate([f["glob"] for _, f in buf])
    mv = np.concatenate([f["move"] for _, f in buf])
    outs = np.concatenate([run_chunk(xb[s:s + B], gb[s:s + B], mv[s:s + B]) for s in range(0, len(mv), B)])
    start = 0
    for key, feats in buf:
        n = len(feats["move"])
        game = _GAME[key]
        futures.append(writer.submit(save_stage, out_dir / f"{key}.npz", outs[start:start + n], feats, game))
        start += n
    return len(buf)


if __name__ == "__main__":
    main()
