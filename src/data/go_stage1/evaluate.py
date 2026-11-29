"""Frozen 400-way evaluation with the tutorial's centroid matching.

Mirrors notebook section 4 (commit 359e06f): every window of a candidate's
games is embedded and averaged into one centroid (window-weighted, not
renormalized); each question's windows are averaged likewise and candidates
are ranked by L2 distance. Candidate centroids use only that candidate's
frozen support games; the model is frozen and nothing adapts to queries.
Truth labels are read only when scoring.
"""

import json
from pathlib import Path

import numpy as np

from go_stage0.validation import evaluate_rankings

from .store import handle_owners, load_frozen_episodes, open_store, sha256_file


def embed_games(model, store, device, gpu_batch=4096):
    """Return per-game float64 embedding sums and window counts."""
    import torch
    sums, counts = None, np.zeros(len(store), dtype=np.int64)
    pending, owners, size = [], [], 0

    def flush():
        nonlocal sums, size
        x = torch.from_numpy(np.concatenate(pending)).to(device).float()
        with torch.no_grad():
            out = model(x).double().cpu().numpy()
        if sums is None:
            sums = np.zeros((len(store), out.shape[1]))
        np.add.at(sums, np.concatenate(owners), out)
        pending.clear()
        owners.clear()
        size = 0

    for i in range(len(store)):
        arr = store.windows(i)
        counts[i] = len(arr)
        for start in range(0, len(arr), gpu_batch):
            part = arr[start:start + gpu_batch]
            if size + len(part) > gpu_batch:
                flush()
            pending.append(part)
            owners.append(np.full(len(part), i))
            size += len(part)
    if pending:
        flush()
    return sums, counts


def rank_candidates(support, queries, game_sums, game_counts, handle_index):
    """Rank all candidates for each query from support/query handles only.

    ``support`` maps candidate -> support handles; ``queries`` is a list of
    query-handle lists. Returns (sorted names, rankings, negative distances,
    number of queries without any window).
    """
    names = sorted(support)
    flat = {h for hs in support.values() for h in hs}
    if any(set(q) & flat for q in queries):
        raise ValueError("query game also used as candidate support")

    def mean(handles):
        rows = [handle_index[h] for h in handles if h in handle_index]
        count = game_counts[rows].sum() if rows else 0
        return game_sums[rows].sum(0) / count if count else None

    centroids = [mean(support[name]) for name in names]
    if any(c is None for c in centroids):
        raise ValueError("candidate without support windows")
    centroids = np.stack(centroids)
    rankings, scores, empty = [], [], 0
    for handles in queries:
        q = mean(handles)
        if q is None:  # tutorial fallback: first candidates in sorted order
            empty += 1
            rankings.append(list(names))
            scores.append(None)
            continue
        distance = np.linalg.norm(centroids - q, axis=1)
        order = np.argsort(distance, kind="stable")
        rankings.append([names[i] for i in order])
        scores.append((-distance[order]).tolist())
    return names, rankings, scores, empty


def evaluate(store_dir, run_dir, manifest_dir, index_report, overlap_report, *,
             checkpoint="best_model.pt", device=None, gpu_batch=4096, predictions=None):
    import torch
    from .train import build_model, seed_everything
    run_dir, store_dir = Path(run_dir), Path(store_dir)
    complete = json.loads((run_dir / "complete.json").read_text())  # only finished runs
    config = json.loads((run_dir / "config.json").read_text())
    if sha256_file(run_dir / checkpoint) != complete["checkpoint_sha256"][checkpoint]:
        raise ValueError("checkpoint differs from completed training record")
    if config["store_meta_sha256"] != sha256_file(store_dir / "meta.json"):
        raise ValueError("run was trained on a different store")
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

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(config["config"]["seed"])
    model = build_model(config["config"])
    model.load_state_dict(torch.load(run_dir / checkpoint, map_location="cpu", weights_only=True))
    model.eval().to(device)
    sums, counts = embed_games(model, store, device, gpu_batch)
    handle_index = {h: i for i, h in enumerate(store.handles)}

    results, rows = {}, []
    for name, episode in episodes.items():
        names, rankings, scores, empty = rank_candidates(
            episode["support"], [q["game_ids"] for q in episode["questions"]], sums, counts, handle_index)
        truths = [q["player_id"] for q in episode["questions"]]
        metrics = evaluate_rankings(zip(truths, rankings, scores))
        full_ranks = np.array([r.index(t) + 1 for t, r in zip(truths, rankings)])
        metrics.update({"n_way": len(names), "query_games": episode["query_games"],
                        "support_games": episode["support_games"],
                        "queries_without_windows": empty,
                        "truth_rank_mean": float(full_ranks.mean()),
                        "truth_rank_median": float(np.median(full_ranks))})
        results[name] = metrics
        rows += [(name, i, *r[:5]) for i, r in enumerate(rankings)]
    if predictions is not None:
        predictions = Path(predictions)
        predictions.parent.mkdir(parents=True, exist_ok=True)
        with predictions.open("x") as handle:
            handle.write("manifest,question_index,top_1,top_2,top_3,top_4,top_5\n")
            handle.writelines(",".join(map(str, row)) + "\n" for row in rows)
    official = [m["official_exponential_top5"] for m in results.values()]
    return {
        "method": "official tutorial player-identification baseline (triplet ResNet, window-mean centroid, L2)",
        "tutorial_commit": meta["tutorial_commit"],
        "comparability": "local frozen 400-way meta-val episodes of prolific held-out players; "
                         "not the official public/private test; the tutorial's public 0.2845 is not reproduced here",
        "checkpoint": checkpoint, "checkpoint_sha256": complete["checkpoint_sha256"][checkpoint],
        "best_epoch_by_train_loss": complete["best_epoch"], "training": config,
        "store_meta_sha256": sha256_file(store_dir / "meta.json"),
        "manifest_sha256": meta["manifest_sha256"],
        "eval_games_embedded": len(store), "eval_windows": int(counts.sum()),
        "device": str(device), "torch": torch.__version__,
        "per_manifest": results,
        "official_exponential_top5_mean_over_manifests": float(np.mean(official)),
    }
