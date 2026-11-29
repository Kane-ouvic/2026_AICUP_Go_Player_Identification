"""Aggregation and ranking rules that never assume one question per candidate.

All functions work on game embeddings of one pool and one model; ensembles
average the per-model score matrices (equivalent to concatenating each model's
normalised vectors for the cosine rules).

Aggregations (query side; candidate prototypes always come from support games only):
  A ``mean``     cos(normalize(mean_i g_i), c_proto)            (11/04 default)
  B ``pairmean`` mean_{i,j} cos(g_i, h_cj)  = <mean g_i, mean h_cj>
  C ``lse``      tau * log mean_i exp(cos(g_i, c_proto) / tau), tau fixed 0.1
Rules on top of A: ``cosine``, ``centered`` (mean candidate prototype removed),
``whitened`` (within-class shrinkage whitening fit on the pool's support games),
``gaussian`` (diagonal Gaussian log-likelihood in whitened space, summed over
query games; alpha 0.1 / lambda 0.5 copied from the 719297 protocol).
"""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-12
EIG_FLOOR = 1e-6
VAR_FLOOR = 1e-6
LSE_TAU = 0.1
WHITEN_ALPHA = 0.1
GAUSS_LAMBDA = 0.5

AGGREGATIONS = ("mean", "pairmean", "lse")
RULES = ("cosine", "centered", "whitened", "gaussian")


def l2n(x, axis=-1):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), EPS)


def contiguous_starts(owner, n):
    """Start offsets if ``owner`` is 0..n-1 in non-decreasing contiguous runs, else None."""
    owner = np.asarray(owner)
    if len(owner) == 0 or owner[0] != 0 or np.any(np.diff(owner) < 0):
        return None
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    if len(starts) != n or owner[-1] != n - 1 or np.any(np.diff(owner[starts]) != 1):
        return None
    return starts


def segment_mean(values, owner, n):
    """Mean of rows of ``values`` grouped by integer ``owner`` in [0, n)."""
    counts = np.bincount(owner, minlength=n).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("a group has no rows")
    starts = contiguous_starts(owner, n)
    if starts is not None:
        sums = np.add.reduceat(np.asarray(values, dtype=np.float64), starts, axis=0)
    else:
        sums = np.zeros((n, values.shape[1]), dtype=np.float64)
        np.add.at(sums, owner, values)
    return sums / counts[:, None], counts


class SupportFit:
    """Support-only statistics of one pool under one model."""

    def __init__(self, support, owner, n_candidates, *, need_whiten=False):
        x = l2n(support)
        self.n = n_candidates
        self.raw_mean, self.counts = segment_mean(x, owner, n_candidates)
        self.proto = l2n(self.raw_mean)
        center = self.proto.mean(0, keepdims=True)
        self.center = center
        self.proto_centered = l2n(self.proto - center)
        self.whitener = None
        if need_whiten:
            self._fit_whitener(x, owner)

    def _fit_whitener(self, x, owner, alpha=WHITEN_ALPHA, lam=GAUSS_LAMBDA):
        d = x.shape[1]
        mean = x.mean(0)
        resid = x - self.raw_mean[owner]
        cov = resid.T @ resid / float(len(x))
        target = (np.trace(cov) / d) * np.eye(d)
        shrunk = (1 - alpha) * cov + alpha * target
        shrunk = 0.5 * (shrunk + shrunk.T)
        eigvals, eigvecs = np.linalg.eigh(shrunk)
        eigvals = np.maximum(eigvals, EIG_FLOOR)
        white_map = eigvecs @ np.diag(1.0 / np.sqrt(eigvals))
        self.whitener = {"mean": mean, "map": white_map}
        self.proto_white = l2n((self.raw_mean - mean) @ white_map)
        z = (x - mean) @ white_map
        mu, _ = segment_mean(z, owner, self.n)
        sq, _ = segment_mean((z - mu[owner]) ** 2, owner, self.n)
        pooled = sq.mean(0)
        var = np.maximum((1 - lam) * sq + lam * pooled[None, :], VAR_FLOOR)
        self.g_mu, self.g_var = mu, var
        inv = 1.0 / var
        self.g_inv = inv
        self.g_mu_inv = mu * inv
        self.g_const = np.sum(mu * mu * inv, axis=1) + np.sum(np.log(var), axis=1)

    def whiten(self, x_unit):
        return (x_unit - self.whitener["mean"]) @ self.whitener["map"]


def query_scores(fit, games, owner, n_questions, *, aggregation="mean", rule="cosine"):
    """Score matrix (Q, P) for questions whose games are rows of ``games``.

    ``owner[i]`` is the question index of game row i.
    """
    x = l2n(games)
    if aggregation == "mean":
        qmean, counts = segment_mean(x, owner, n_questions)
        if rule == "cosine":
            return l2n(qmean) @ fit.proto.T
        if rule == "centered":
            return l2n(l2n(qmean) - fit.center) @ fit.proto_centered.T
        if fit.whitener is None:
            raise ValueError("rule needs a whitened fit")
        if rule == "whitened":
            return l2n((qmean - fit.whitener["mean"]) @ fit.whitener["map"]) @ fit.proto_white.T
        if rule == "gaussian":
            z = fit.whiten(x)
            m, _ = segment_mean(z, owner, n_questions)
            sm, _ = segment_mean(z * z, owner, n_questions)
            ll = -0.5 * (sm @ fit.g_inv.T - 2.0 * (m @ fit.g_mu_inv.T) + fit.g_const[None, :])
            return ll * counts[:, None]
        raise ValueError(f"unknown rule {rule}")
    if rule != "cosine":
        raise ValueError("rules other than cosine are defined on aggregation 'mean' only")
    if aggregation == "pairmean":
        qmean, _ = segment_mean(x, owner, n_questions)
        return qmean @ fit.raw_mean.T
    if aggregation == "lse":
        per_game = x @ fit.proto.T / LSE_TAU
        starts = contiguous_starts(owner, n_questions)
        if starts is not None:
            top = np.maximum.reduceat(per_game, starts, axis=0)
            acc = np.add.reduceat(np.exp(per_game - top[owner]), starts, axis=0)
        else:
            top = np.full((n_questions, per_game.shape[1]), -np.inf)
            np.maximum.at(top, owner, per_game)
            acc = np.zeros_like(top)
            np.add.at(acc, owner, np.exp(per_game - top[owner]))
        counts = np.bincount(owner, minlength=n_questions).astype(np.float64)
        return LSE_TAU * (top + np.log(acc) - np.log(counts)[:, None])
    raise ValueError(f"unknown aggregation {aggregation}")


def truth_rank0(scores, truth):
    """0-based rank of the truth under a stable descending sort; -1 truth -> -1."""
    scores = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.int64)
    out = np.full(len(truth), -1, dtype=np.int64)
    present = truth >= 0
    if not present.any():
        return out
    s = scores[present]
    t = truth[present]
    st = s[np.arange(len(t)), t][:, None]
    idx = np.arange(s.shape[1])[None, :]
    rank = (s > st).sum(1) + ((s == st) & (idx < t[:, None])).sum(1)
    out[present] = rank
    return out


def official_from_rank0(rank0):
    rank0 = np.asarray(rank0)
    return np.where((rank0 >= 0) & (rank0 < 5), np.exp(-np.clip(rank0, 0, 50).astype(np.float64)), 0.0)


def topk_from_scores(scores, k):
    """Stable descending order (ties by candidate index), first k indices per row."""
    order = np.argsort(-np.asarray(scores, dtype=np.float64), axis=1, kind="stable")
    return order[:, :k]


def hungarian_topk(scores, k):
    """Reference only: hard assignment for rank 1 (frozen semantics), stable order after."""
    from scipy.optimize import linear_sum_assignment

    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, axis=1, kind="stable")
    rows, cols = linear_sum_assignment(-scores)
    assigned = dict(zip(rows.tolist(), cols.tolist()))
    out = np.zeros((scores.shape[0], k), dtype=np.int64)
    for i, row in enumerate(order):
        first = assigned.get(i, int(row[0]))
        rest = [int(j) for j in row if j != first][: k - 1]
        out[i] = [first] + rest
    return out


def sinkhorn_scores(scores, tau=0.05, iterations=50):
    log_k = np.asarray(scores, dtype=np.float64) / tau
    log_u = np.zeros(log_k.shape[0])
    log_v = np.zeros(log_k.shape[1])
    for _ in range(iterations):
        log_u = -np.logaddexp.reduce(log_k + log_v[None, :], axis=1)
        log_v = -np.logaddexp.reduce(log_k + log_u[:, None], axis=0)
    return log_k + log_u[:, None] + log_v[None, :]


def rank0_from_topk(topk, truth):
    out = np.full(len(truth), -1, dtype=np.int64)
    for i, (row, t) in enumerate(zip(topk, truth)):
        if t < 0:
            continue
        hits = np.nonzero(row == t)[0]
        out[i] = int(hits[0]) if len(hits) else 99
    return out


def exp_score(rank0):
    return math.exp(-rank0) if 0 <= rank0 < 5 else 0.0
