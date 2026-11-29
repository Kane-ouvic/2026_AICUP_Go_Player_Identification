#!/usr/bin/env python3
"""Embed one shard of the evaluation games with every checkpoint under 8 symmetries.

Stores, per model, the symmetry-0 embedding and the 8-way TTA embedding
(normalize(mean_s normalize(e_s))) of every game in the shard. Games are sorted
by move count before batching (less padding); shards are round-robin over that
order so the four GPUs get similar work.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import t1core  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evalset", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-games", type=int, default=64)
    ap.add_argument("--loader-workers", type=int, default=10)
    ap.add_argument("--syms", default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("GPU embedding: run inside Slurm")
    import torch

    t_start = time.time()
    device = torch.device("cuda")
    target = args.out / f"shard-{args.shard}-of-{args.shards}.npz"
    if target.exists():
        raise SystemExit(f"{target} exists")
    args.out.mkdir(parents=True, exist_ok=True)
    z = np.load(args.evalset / "games.npz")
    handles = json.loads((args.evalset / "handles.json").read_text())
    offsets, ok = z["offsets"], z["ok"]
    point, black, start, end, tblack = z["point"], z["black"], z["start"], z["end"], z["target_black"]
    n_moves = np.zeros(len(handles), np.int64)
    for i in range(len(handles)):
        s0, s1 = offsets[i], offsets[i + 1]
        n_moves[i] = int((black[s0:s1] == tblack[i]).sum())
    usable = np.nonzero(ok & (n_moves > 0))[0]
    order = usable[np.argsort(np.minimum(n_moves[usable], 256), kind="stable")]
    mine = order[args.shard::args.shards]
    replayed = []
    for i in mine:
        s0, s1 = offsets[i], offsets[i + 1]
        rec = (point[s0:s1], black[s0:s1], start[s0:s1], end[s0:s1], bool(tblack[i]))
        replayed.append((handles[i], rec, None, False))
    spec = json.loads(args.models.read_text())
    models = []
    infos = []
    for m in spec["models"]:
        model, info = t1core.load_model(m["run_dir"], m["checkpoint"], m["sha256"], device)
        models.append((m["name"], model))
        infos.append(dict(info, name=m["name"]))
    syms = tuple(int(s) for s in args.syms.split(","))
    print(json.dumps({"shard": args.shard, "games": len(replayed), "models": [m[0] for m in models],
                      "syms": syms, "gpu": t1core.gpu_name()}), flush=True)
    embs, skipped, stats = t1core.embed_replayed(
        replayed, models, device, syms=syms, max_moves=256, batch_games=args.batch_games,
        chunk_games=args.batch_games * 64, loader_workers=args.loader_workers,
        progress_label=f"shard{args.shard}", progress_every=2000)
    arrays = {"keys": np.array([r[0] for r in replayed]), "valid": embs[models[0][0]]["valid"]}
    for name, _m in models:
        arrays[f"{name}_sym0"] = embs[name]["sym0"]
        arrays[f"{name}_tta"] = embs[name]["tta"]
    tmp = target.with_suffix(".partial.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, target)
    receipt = {"shard": args.shard, "shards": args.shards, "games": len(replayed), "stats": stats,
               "models": infos, "env": t1core.env_info(), "wall_seconds": time.time() - t_start,
               "output": t1core.file_digest(target), "code_sha256": t1core.code_digests()}
    (args.out / f"shard-{args.shard}-of-{args.shards}.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"shard": args.shard, "wall_seconds": receipt["wall_seconds"],
                      "games_per_second": len(replayed) / max(stats["embed_seconds"], 1e-9)}), flush=True)


if __name__ == "__main__":
    main()
