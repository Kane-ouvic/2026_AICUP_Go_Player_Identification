"""Embedding games and ranking candidates for identification episodes.

Ranking variants (all use candidate *support* games only; nothing adapts to queries):

* ``cosine``: query vector vs. candidate centroid cosine similarity.
* ``centered``: subtract the mean candidate centroid from centroids and queries
  first (reduces hubness; standard trick in few-shot retrieval).
* ``sinkhorn``: soft one-to-one prior. The official pools have 400 questions and
  400 candidates, and the tutorial sampler asks one question per candidate.
  Sinkhorn-normalising exp(sim / tau) over rows and columns re-weights the
  matrix without hard commitment; rows remain usable rankings.
* ``hungarian``: hard one-to-one assignment for the top-1 slot (then cosine order
  for ranks 2-5). Only valid if every candidate answers exactly one question.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from go_stage0.validation import evaluate_rankings

from .data import GameDataset, collate_games

VARIANTS = ("cosine", "centered", "sinkhorn", "hungarian")


def embed_games(model, store_dir, split, indices, device, *, max_moves, batch_games=64,
                num_workers=0):
    """Return (E,) float32 game embeddings for ``indices`` (rows aligned to indices)."""
    dataset = GameDataset(store_dir, split, indices, max_moves)
    loader = DataLoader(dataset, batch_size=batch_games, shuffle=False, num_workers=num_workers,
                        collate_fn=collate_games, pin_memory=device.type == "cuda")
    out = np.zeros((len(indices), model.cfg["embed_dim"]), dtype=np.float32)
    position = {int(i): j for j, i in enumerate(indices)}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            planes, points, times, mask = (batch[k].to(device, non_blocking=True)
                                           for k in ("planes", "points", "times", "mask"))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                emb = model(planes, points, times, mask)[0]
            emb = emb.float().cpu().numpy()
            for row, i in zip(emb, batch["extra"].tolist()):
                out[position[i]] = row
    return out


def embed_batches(model, batches, device):
    """Embed an iterable of collated batches (used by the predict pipeline)."""
    rows = []
    model.eval()
    with torch.no_grad():
        for batch in batches:
            planes, points, times, mask = (batch[k].to(device, non_blocking=True)
                                           for k in ("planes", "points", "times", "mask"))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                rows.append(model(planes, points, times, mask)[0].float().cpu().numpy())
    return np.concatenate(rows) if rows else np.zeros((0, model.cfg["embed_dim"]), np.float32)


def _normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def prototype(vectors):
    return _normalize(_normalize(vectors).mean(0)) if len(vectors) else None


def similarity_matrix(query_vectors, centroid_vectors, *, centered=False):
    q, c = np.asarray(query_vectors, np.float64), np.asarray(centroid_vectors, np.float64)
    if centered:
        mean = c.mean(0, keepdims=True)
        q, c = _normalize(q - mean), _normalize(c - mean)
    return q @ c.T


def sinkhorn(sim, *, tau=0.05, iterations=50):
    """Row/column-normalised exp(sim / tau) in the log domain (returns log-potentials)."""
    log_k = sim / tau
    log_u = np.zeros(sim.shape[0])
    log_v = np.zeros(sim.shape[1])
    for _ in range(iterations):
        log_u = -np.logaddexp.reduce(log_k + log_v[None, :], axis=1)
        log_v = -np.logaddexp.reduce(log_k + log_u[:, None], axis=0)
    return log_k + log_u[:, None] + log_v[None, :]


def rank_variants(sim, names, *, variants=VARIANTS, tau=0.05):
    """sim (Q, C) -> {variant: list of ranked candidate lists}."""
    sim = np.asarray(sim, np.float64)
    out = {}
    cosine_order = np.argsort(-sim, axis=1, kind="stable")
    if "cosine" in variants:
        out["cosine"] = [[names[j] for j in row] for row in cosine_order]
    if "sinkhorn" in variants:
        soft = sinkhorn(sim, tau=tau)
        out["sinkhorn"] = [[names[j] for j in row] for row in np.argsort(-soft, axis=1, kind="stable")]
    if "hungarian" in variants:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(-sim)
        assigned = dict(zip(rows.tolist(), cols.tolist()))
        ranked = []
        for i, row in enumerate(cosine_order):
            first = assigned.get(i, int(row[0]))
            ranked.append([names[first]] + [names[j] for j in row if j != first])
        out["hungarian"] = ranked
    return out


def score_episode(support_vectors, query_sets, truths, names, *, variants=VARIANTS, tau=0.05):
    """Score one episode under every variant.

    ``support_vectors``: {candidate: (n_i, E) game embeddings}; ``query_sets``: list of
    (k, E) arrays; ``truths``: list of true candidate names; ``names``: sorted candidates.
    """
    centroids = np.stack([prototype(support_vectors[n]) for n in names])
    queries = np.stack([prototype(q) for q in query_sets])
    results, rankings = {}, {}
    for variant in variants:
        sim = similarity_matrix(queries, centroids, centered=(variant == "centered"))
        key = "cosine" if variant == "centered" else variant
        ranked = rank_variants(sim, names, variants=(key,), tau=tau)[key]
        rankings[variant] = ranked
        metrics = evaluate_rankings((t, r, None) for t, r in zip(truths, ranked))
        full = np.array([r.index(t) + 1 for t, r in zip(truths, ranked)])
        metrics.update({"truth_rank_mean": float(full.mean()), "truth_rank_median": float(np.median(full))})
        results[variant] = metrics
    return results, rankings
