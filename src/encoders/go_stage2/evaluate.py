"""Frozen 400-way evaluation of a Stage-2 run under every ranking variant."""

import json
from pathlib import Path

import numpy as np
import torch

from go_stage1.store import handle_owners, load_frozen_episodes, open_store, sha256_file

from .episodes import VARIANTS, embed_games, score_episode
from .train import build_model


def load_run(run_dir, checkpoint, device):
    run_dir = Path(run_dir)
    complete = json.loads((run_dir / "complete.json").read_text())  # only finished runs
    config = json.loads((run_dir / "config.json").read_text())
    if sha256_file(run_dir / checkpoint) != complete["checkpoint_sha256"][checkpoint]:
        raise ValueError("checkpoint differs from completed training record")
    model = build_model(config["config"])
    model.load_state_dict(torch.load(run_dir / checkpoint, map_location="cpu", weights_only=True))
    return model.eval().to(device), config, complete


def evaluate(store_dir, run_dir, manifest_dir, index_report, overlap_report, *,
             checkpoint="best_model.pt", device=None, batch_games=64, num_workers=0,
             max_moves=None, tau=0.05, predictions=None):
    run_dir, store_dir = Path(run_dir), Path(store_dir)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, config, complete = load_run(run_dir, checkpoint, device)
    if config["store_meta_sha256"] != sha256_file(store_dir / "meta.json"):
        raise ValueError("run was trained on a different store")
    max_moves = max_moves or config["config"]["eval_max_moves"]
    episodes = load_frozen_episodes(manifest_dir, index_report, overlap_report)
    meta, store = open_store(store_dir, "eval")
    if meta["manifest_sha256"] != {name: sha256_file(Path(manifest_dir) / name) for name in episodes}:
        raise ValueError("store was built from different manifests")
    owners = handle_owners(episodes)
    train_store = open_store(store_dir, "train")[1]
    candidates = set(next(iter(episodes.values()))["candidates"])
    if candidates & set(train_store.players) or set(owners) & set(train_store.handles):
        raise AssertionError("meta-train store overlaps frozen episodes")
    if not set(store.handles) <= set(owners):
        raise AssertionError("eval store holds games outside frozen episodes")

    emb = embed_games(model, store_dir, "eval", np.arange(len(store)), device, max_moves=max_moves,
                      batch_games=batch_games, num_workers=num_workers)
    row = {h: i for i, h in enumerate(store.handles)}

    results, rows = {}, []
    for name, episode in episodes.items():
        names = sorted(episode["support"])
        support_vectors = {p: emb[[row[h] for h in episode["support"][p] if h in row]] for p in names}
        if any(len(v) == 0 for v in support_vectors.values()):
            raise ValueError("candidate without usable support games")
        query_sets, truths, empty = [], [], 0
        for q in episode["questions"]:
            vec = emb[[row[h] for h in q["game_ids"] if h in row]]
            if len(vec) == 0:
                empty += 1
                vec = np.zeros((1, emb.shape[1]), np.float32)
            query_sets.append(vec)
            truths.append(q["player_id"])
        metrics, rankings = score_episode(support_vectors, query_sets, truths, names, tau=tau)
        for variant in metrics:
            metrics[variant].update({"n_way": len(names), "query_games": episode["query_games"],
                                     "support_games": episode["support_games"],
                                     "queries_without_games": empty})
        results[name] = metrics
        rows += [(name, variant, i, *r[:5]) for variant, ranked in rankings.items()
                 for i, r in enumerate(ranked)]
    if predictions is not None:
        predictions = Path(predictions)
        predictions.parent.mkdir(parents=True, exist_ok=True)
        with predictions.open("x") as handle:
            handle.write("manifest,variant,question_index,top_1,top_2,top_3,top_4,top_5\n")
            handle.writelines(",".join(map(str, r)) + "\n" for r in rows)
    summary = {variant: float(np.mean([results[n][variant]["official_exponential_top5"] for n in results]))
               for variant in VARIANTS}
    return {
        "method": "stage-2 move-encoder + game transformer + GE2E (chess-stylometry adaptation)",
        "comparability": "local frozen 400-way meta-val episodes of prolific held-out players; "
                         "not the official public/private test",
        "checkpoint": checkpoint, "checkpoint_sha256": complete["checkpoint_sha256"][checkpoint],
        "best_epoch_by_dev": complete["best_epoch"], "best_dev_official": complete["best_dev_official"],
        "training": config, "store_meta_sha256": sha256_file(store_dir / "meta.json"),
        "manifest_sha256": meta["manifest_sha256"], "eval_games_embedded": len(store),
        "eval_max_moves": max_moves, "sinkhorn_tau": tau, "device": str(device), "torch": torch.__version__,
        "per_manifest": results, "official_exponential_top5_mean_over_manifests": summary,
    }
