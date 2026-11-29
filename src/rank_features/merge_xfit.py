"""Round 2 merge: staging (M1 / M2) -> feats_xfit/<group>/<key>.npz (feats/ format + source fields).

source per game: "M1" or "M2" (the model that did not see the player) or "avg" (mean of the two models'
per-move log-probs: fit, test and val-player expand games). Fit/test also keep logp_m1 / logp_m2.
Writes questions.json (fit/test, copied from feats/), index/games.json, manifest.json and
markers/hslft-xfit-<group>.done.
"""
from __future__ import annotations

import argparse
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
import infer_xfit as X  # noqa: E402

WORK = GP.path("rank_work")
OUT = WORK / "feats_xfit"
MARK = WORK / "markers"
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
_CTX = {}


def gtp_of(m):
    return X.IF.gtp_of(int(m))


def merge_one(game):
    group, mapping, keep_both = _CTX["group"], _CTX["mapping"], _CTX["keep_both"]
    st = {}
    for tag in game["need"]:
        with np.load(X.STAGE / group / tag / f"{game['key']}.npz") as z:
            st[tag] = {k: z[k] for k in z.files}
    tags = sorted(st)
    ref = st[tags[0]]
    for t in tags[1:]:
        if not np.array_equal(st[t]["moves"], ref["moves"]) or not np.array_equal(st[t]["is_target"], ref["is_target"]):
            raise ValueError(f"stage mismatch {game['key']}")
    if len(tags) == 2:
        logp = 0.5 * (st["M1"]["logp"] + st["M2"]["logp"])
        source = "avg"
    else:
        logp = ref["logp"]
        source = tags[0]
    n = len(ref["moves"])
    extra = {}
    if keep_both:
        extra = {"logp_m1": st["M1"]["logp"], "logp_m2": st["M2"]["logp"]}
    path = OUT / group / f"{game['key']}.npz"
    tmp = OUT / group / f".{game['key']}.partial.npz"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, turn=np.arange(n, dtype=np.int16),
                            mover=np.where(ref["mover_black"], "B", "W"),
                            gtp=np.asarray([gtp_of(m) for m in ref["moves"]]), is_target=ref["is_target"],
                            logp=logp.astype(np.float32), classes=np.asarray(RANKS), profiles=np.asarray(mapping),
                            hd=ref["hd"], komi=ref["komi"], game_key=np.asarray(game["key"]),
                            player_id=np.asarray(str(game.get("player_id", ""))),
                            label=np.int8(game.get("label", -1)), source=np.asarray(source), **extra)
    tmp.replace(path)
    return game["key"], source, n, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run under sbatch")
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    t0 = time.time()
    g = args.group
    games = X.group_games(g, "M1")
    infos = {}
    for tag in ("M1", "M2"):
        p = X.STAGE / g / tag / "_done.json"
        if not p.exists():
            raise SystemExit(f"stage {tag} of {g} not done")
        infos[tag] = json.loads(p.read_text())
    if infos["M1"]["mapping"] != infos["M2"]["mapping"]:
        raise SystemExit("mapping differs between M1 and M2")
    (OUT / g).mkdir(parents=True, exist_ok=True)
    _CTX.update(group=g, mapping=infos["M1"]["mapping"], keep_both=g in ("fit", "test"))
    with mp.get_context("fork").Pool(args.workers) as pool:
        res = pool.map(merge_one, games, chunksize=64)
    sources = {}
    for _, s, _, _ in res:
        sources[s] = sources.get(s, 0) + 1
    listing = hashlib.sha256("".join(f"{k} {h}\n" for k, _, _, h in sorted(res)).encode()).hexdigest()
    index = [{"game_key": k, "source": s, "n_moves": n, "player_id": gm.get("player_id"), "label": gm.get("label"),
              "hd": gm["hd"]} for (k, s, n, _), gm in zip(res, games)]
    (OUT / g / "index").mkdir(exist_ok=True)
    (OUT / g / "index" / "games.json").write_text(json.dumps(index) + "\n")
    if g in ("fit", "test"):
        (OUT / g / "questions.json").write_text((WORK / "feats" / g / "questions.json").read_text())
    manifest = {"group": g, "games": len(res), "moves": int(sum(n for _, _, n, _ in res)), "sources": sources,
                "listing_sha256": listing, "models": {t: {"path": infos[t]["model"], "sha256": infos[t]["model_sha256"]}
                                                      for t in ("M1", "M2")},
                "mapping": infos["M1"]["mapping"], "classes": list(RANKS),
                "rule": "K1 players -> M2, K2 players -> M1, val/fit/test -> mean of M1 and M2 per-move logp",
                "split": "data/xfit_split.json", "format": "feats/ per-game npz + game_key, player_id, label, source "
                "(fit/test also logp_m1, logp_m2)", "seconds": round(time.time() - t0, 1),
                "job_id": os.environ.get("SLURM_JOB_ID")}
    (OUT / g / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    MARK.mkdir(exist_ok=True)
    (MARK / f"hslft-xfit-{g}.done").write_text(json.dumps({"group": g, "games": len(res), "sources": sources,
                                                           "listing_sha256": listing, "end": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                           "job_id": os.environ.get("SLURM_JOB_ID")}) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
