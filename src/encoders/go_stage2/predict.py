"""Official test-set prediction: candidate/query CSVs -> submission_player.csv.

Follows the tutorial contract (``reports/submission_contract.md``): candidates
``game_id,player_id,sgf_content,color``; queries ``question_id,num_games,
sgf_1..sgf_20,color_1..color_20``; output ``question_id,top_1..top_5`` with
public and private rows combined. Public and private pools are never mixed.
"""

import csv
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from go_stage1.features import replay

from .data import collate_games, game_tensors
from .episodes import embed_batches, prototype, rank_variants, similarity_matrix

csv.field_size_limit(10_000_000)


def _replay(job):
    key, content, color = job
    try:
        r = replay(content, color)
    except Exception as exc:  # unreplayable game: skipped like the tutorial
        return key, None, f"{type(exc).__name__}"
    return key, (r.point, r.black, r.start, r.end, r.target_black), None


def _embed_jobs(model, jobs, device, *, max_moves, batch_games, workers):
    """jobs: list of (key, sgf, color) -> ({key: embedding}, skipped)."""
    if workers > 1:
        with get_context("spawn").Pool(workers) as pool:
            replayed = pool.map(_replay, jobs, chunksize=64)
    else:
        replayed = list(map(_replay, jobs))
    vectors, skipped, items, keys = {}, {}, [], []
    for key, record, error in replayed:
        if record is None:
            skipped[key] = error
            continue
        planes, points, times = game_tensors(*record, max_moves=max_moves)
        if len(points) == 0:
            skipped[key] = "no_target_moves"
            continue
        items.append((planes, points, times))
        keys.append(key)
    for start in range(0, len(items), batch_games):
        chunk = items[start:start + batch_games]
        emb = embed_batches(model, [collate_games(chunk)], device)
        for key, row in zip(keys[start:start + batch_games], emb):
            vectors[key] = row
    return vectors, skipped


def read_candidates(path, prefix):
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if not row["player_id"].startswith(f"{prefix}_p_"):
                raise ValueError(f"{path}: player_id {row['player_id']!r} lacks {prefix}_p_ prefix")
            rows.append((row["game_id"], row["player_id"], row["sgf_content"], row["color"]))
    return rows


def read_queries(path, prefix):
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            qid = row["question_id"]
            if not qid.startswith(f"{prefix}_"):
                raise ValueError(f"{path}: question_id {qid!r} lacks {prefix}_ prefix")
            n = int(row["num_games"])
            if not 1 <= n <= 20:
                raise ValueError(f"{path}: num_games {n} out of range for {qid}")
            games = [(row[f"sgf_{i}"], row[f"color_{i}"]) for i in range(1, n + 1)]
            rows.append((qid, games))
    return rows


def predict_pool(model, candidates, queries, device, *, variant, max_moves, batch_games, workers, tau):
    """Return ([(question_id, top5)], diagnostics) for one public/private pool."""
    jobs = [(f"c:{gid}", sgf, color) for gid, _, sgf, color in candidates]
    jobs += [(f"q:{qid}:{i}", sgf, color) for qid, games in queries for i, (sgf, color) in enumerate(games)]
    vectors, skipped = _embed_jobs(model, jobs, device, max_moves=max_moves, batch_games=batch_games,
                                   workers=workers)
    by_player = {}
    for gid, pid, _, _ in candidates:
        if f"c:{gid}" in vectors:
            by_player.setdefault(pid, []).append(vectors[f"c:{gid}"])
    names = sorted({pid for _, pid, _, _ in candidates})
    missing = [p for p in names if p not in by_player]
    if missing:
        raise ValueError(f"candidates without any usable game: {missing[:5]}")
    centroids = np.stack([prototype(np.stack(by_player[p])) for p in names])
    query_vectors, empty = [], 0
    for qid, games in queries:
        vecs = [vectors[f"q:{qid}:{i}"] for i in range(len(games)) if f"q:{qid}:{i}" in vectors]
        if not vecs:
            empty += 1
            query_vectors.append(np.zeros(centroids.shape[1]))
        else:
            query_vectors.append(prototype(np.stack(vecs)))
    sim = similarity_matrix(np.stack(query_vectors), centroids, centered=(variant == "centered"))
    key = "cosine" if variant == "centered" else variant
    ranked = rank_variants(sim, names, variants=(key,), tau=tau)[key]
    rows = [(qid, r[:5]) for (qid, _), r in zip(queries, ranked)]
    return rows, {"candidate_games": len(candidates), "candidate_players": len(names),
                  "questions": len(queries), "skipped_games": len(skipped), "queries_without_games": empty}


def predict(model, *, public_candidates, private_candidates, public_queries, private_queries, output,
            device, variant="cosine", max_moves=256, batch_games=64, workers=8, tau=0.05):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    all_rows, diagnostics = [], {}
    for prefix, cand_path, query_path in (("pub", public_candidates, public_queries),
                                          ("priv", private_candidates, private_queries)):
        candidates = read_candidates(cand_path, prefix)
        queries = read_queries(query_path, prefix)
        rows, diag = predict_pool(model, candidates, queries, device, variant=variant, max_moves=max_moves,
                                  batch_games=batch_games, workers=workers, tau=tau)
        all_rows += rows
        diagnostics[prefix] = diag
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        for qid, top in all_rows:
            writer.writerow([qid, *top])
    return {"rows": len(all_rows), "variant": variant, "pools": diagnostics}
