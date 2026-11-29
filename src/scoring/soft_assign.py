#!/usr/bin/env python
"""Soft assignment over a pool's questions - the last step of the final system.

Every earlier step ranks each question on its own. In the new pools most questions come from different players, so the
questions of one pool compete for the candidates. Model for one pool with Q questions and C candidates and composite
score matrix S:
  per question   p_q(c) = softmax_c(beta_k * S[q, c]),  one beta per number of question games k (fit_beta, labelled harness pools)
  joint prior    P(y) proportional to rho ** K(y),  K(y) = Q - number of distinct candidates used by the answer vector y
                 (rho = 1: questions independent; rho -> 0: every question a different player)
  rho            estimated for each pool WITHOUT labels: root of E_posterior[K | rho] - E_prior[K | rho]
  answer         candidates ranked by the posterior marginal P(y_q = c | S)  (Gibbs + swap sampler, Rao-Blackwellised)
If the estimate is rho = 1 the ranking is returned unchanged.

  python soft_assign.py selftest      synthetic check (with-replacement pool -> rho near 1, distinct pool -> rho near 0 and a gain)

The functions below are copied unchanged from the script that produced the submitted file.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time
from math import lgamma

import numpy as np


RHO_GRID = (0.7, 0.5, 0.35, 0.2, 0.1, 0.05, 0.02, 0.01, 0.003)


PASS1 = {"chains": 24, "burn": 100, "keep": 300}


PASS2 = {"chains": 64, "burn": 100, "keep": 300}


MAX_PAIRS = 6000


SEED = 20261114


POOL_B, POOL_SEED = 4000, 20261113


KS = (1, 2, 3, 5)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ model


def prior_K(Q, C, rho):
    """Exact E[K] under P(y) ∝ rho^K(y), K = Q − #distinct, y in C^Q."""
    ls = np.full(Q + 1, -np.inf)
    ls[0] = 0.0  # log S(0, 0)
    for n in range(1, Q + 1):
        new = np.full(Q + 1, -np.inf)
        d = np.arange(1, n + 1)
        new[1:n + 1] = np.logaddexp(np.log(d) + ls[1:n + 1], ls[0:n])
        ls = new
    d = np.arange(1, min(Q, C) + 1)
    lw = (Q - d) * np.log(rho) + lgamma(C + 1) - np.array([lgamma(C - x + 1) for x in d]) + ls[1:len(d) + 1]
    w = np.exp(lw - lw.max())
    w /= w.sum()
    return float(((Q - d) * w).sum())


def indep_K(logp):
    """E[K] at rho = 1 (independent questions)."""
    p = np.exp(logp)
    free = np.exp(np.log1p(-np.minimum(p, 1 - 1e-12)).sum(0))
    return float(logp.shape[0] - (1.0 - free).sum())


def pair_list(logp):
    p = np.exp(logp)
    top = np.argsort(-p, 1)[:, :3]
    owners = {}
    for q in range(p.shape[0]):
        for c in top[q]:
            owners.setdefault(int(c), []).append(q)
    w = {}
    for c, qs in owners.items():
        for i in range(len(qs)):
            for j in range(i + 1, len(qs)):
                key = (qs[i], qs[j])
                w[key] = w.get(key, 0.0) + float(p[qs[i], c] * p[qs[j], c])
    pairs = sorted(w, key=lambda k: (-w[k], k))[:MAX_PAIRS]
    return np.array(pairs, np.int64).reshape(-1, 2)


def sample(logp, rhos, chains, burn, keep, seed, states=None):
    """Gibbs + swap sampler, vectorised over (rho, chain). Returns Rao-Blackwellised marginals (R, Q, C) and E[K] (R,)."""
    rng = np.random.default_rng(seed)
    Q, C = logp.shape
    R = len(rhos)
    rho3 = np.asarray(rhos, np.float64)[:, None, None]
    p = np.exp(logp)
    cdf = np.cumsum(p, 1)
    y = np.empty((R, chains, Q), np.int64)
    for q in range(Q):
        y[:, :, q] = np.minimum(np.searchsorted(cdf[q], rng.random((R, chains))), C - 1)
    ri, ni = np.meshgrid(np.arange(R), np.arange(chains), indexing="ij")
    m = np.zeros((R, chains, C), np.int32)
    for q in range(Q):
        m[ri, ni, y[:, :, q]] += 1
    pairs = pair_list(logp)
    acc = np.zeros((R, Q, C))
    ksum = np.zeros(R)
    for sweep in range(burn + keep):
        for q in rng.permutation(Q):
            m[ri, ni, y[:, :, q]] -= 1
            pr = p[q][None, None, :] * np.where(m > 0, rho3, 1.0)
            pr /= pr.sum(-1, keepdims=True)
            if sweep >= burn:
                acc[:, q, :] += pr.mean(1)
            cs = np.cumsum(pr, -1)
            u = rng.random((R, chains, 1))
            yn = np.minimum((cs < u).sum(-1), C - 1)
            y[:, :, q] = yn
            m[ri, ni, yn] += 1
        if len(pairs):
            us = np.log(rng.random((len(pairs), R, chains)))
            for j in rng.permutation(len(pairs)):
                a_q, b_q = pairs[j]
                a, b = y[:, :, a_q], y[:, :, b_q]
                lr = logp[a_q][b] + logp[b_q][a] - logp[a_q][a] - logp[b_q][b]
                ok = (us[j] < lr) & (a != b)
                y[:, :, a_q], y[:, :, b_q] = np.where(ok, b, a), np.where(ok, a, b)
        if sweep >= burn:
            ksum += (Q - (m > 0).sum(-1)).mean(1)
            if states is not None and (sweep - burn) % 10 == 9:
                states.append(y[0].copy())
    return acc / keep, ksum / keep


def solve_rho(g1, grid, g):
    """Root of g going down from rho = 1 (PLAN.md)."""
    if g1 >= 0:
        return 1.0
    prev_r, prev_g = 1.0, g1
    for r, gv in zip(grid, g):
        if gv >= 0:
            t = prev_g / (prev_g - gv)
            return float(np.exp(np.log(prev_r) + t * (np.log(r) - np.log(prev_r))))
        prev_r, prev_g = r, gv
    return float(grid[-1])


def assign_pool(args):
    """One pool: label-free rho estimate, marginals at rho_hat, and marginals on the grid (descriptive)."""
    name, S, ks, beta, seed, prior = args
    t0 = time.time()
    b = np.array([beta[int(k)] for k in ks])[:, None]
    z = b * S
    logp = z - np.logaddexp.reduce(z, 1, keepdims=True)
    Q, C = logp.shape
    g1 = indep_K(logp) - prior[1.0]
    marg1, k1 = sample(logp, RHO_GRID, PASS1["chains"], PASS1["burn"], PASS1["keep"], seed)
    g = [float(k1[i] - prior[r]) for i, r in enumerate(RHO_GRID)]
    rho = solve_rho(g1, RHO_GRID, g)
    if rho >= 1.0:
        final = S.copy()
        k2 = indep_K(logp)
    else:
        marg2, kk = sample(logp, [rho], PASS2["chains"], PASS2["burn"], PASS2["keep"], seed + 7919)
        final = np.log(np.maximum(marg2[0], 1e-300)) + 1e-9 * S
        k2 = float(kk[0])
    grid_scores = {r: np.log(np.maximum(marg1[i], 1e-300)) + 1e-9 * S for i, r in enumerate(RHO_GRID)}
    info = {"rho_hat": rho, "g_at_1": float(g1), "g_grid": dict(zip(map(str, RHO_GRID), g)), "E_post_K_at_rho_hat": k2,
            "E_post_K_indep": float(indep_K(logp)), "pairs": int(len(pair_list(logp))), "seconds": round(time.time() - t0, 1)}
    return name, final, grid_scores, info


def fit_beta(mats, truths, kss):
    """One beta per k: minimum mean cross-entropy of softmax(beta * S)."""
    from scipy.optimize import minimize_scalar
    out = {}
    for k in KS:
        rows = [(S[ks == k], t[ks == k]) for S, t, ks in zip(mats, truths, kss)]

        def ce(lb):
            b = np.exp(lb)
            tot, n = 0.0, 0
            for S, t in rows:
                z = b * S
                lp = z - np.logaddexp.reduce(z, 1, keepdims=True)
                tot -= lp[np.arange(len(t)), t].sum()
                n += len(t)
            return tot / n
        r = minimize_scalar(ce, bounds=(np.log(0.05), np.log(20.0)), method="bounded", options={"xatol": 1e-4})
        out[k] = float(np.exp(r.x))
    return out


def run_pools(tasks, workers):
    if workers <= 1:
        return [assign_pool(t) for t in tasks]
    with cf.ProcessPoolExecutor(workers) as ex:
        return list(ex.map(assign_pool, tasks))


# ------------------------------------------------------------------------------------------------ self-test


def official(scores, truth):
    r = (scores > scores[np.arange(len(truth)), truth][:, None]).sum(1)
    return np.where(r < 5, np.exp(-r.astype(np.float64)), 0.0)


def selftest():
    rng = np.random.default_rng(1)
    Q, C = 400, 600
    prior = {r: prior_K(Q, C, r) for r in (1.0,) + RHO_GRID}
    want = Q - C * (1 - (1 - 1 / C) ** Q)
    assert abs(prior[1.0] - want) < 1e-6, (prior[1.0], want)
    assert all(prior[a] > prior[b] for a, b in zip((1.0,) + RHO_GRID, RHO_GRID)), prior
    res = {}
    for design in ("with_replacement", "distinct"):
        truth = rng.integers(0, C, Q) if design == "with_replacement" else rng.permutation(C)[:Q]
        mu = np.repeat([2.5, 3.5, 4.5, 5.5], Q // 4)
        S = rng.standard_normal((Q, C))
        S[np.arange(Q), truth] += mu
        S = S * mu[:, None]  # log-likelihood ratio of N(mu,1) vs N(0,1) is mu*s + const: calibrated at beta = 1
        ks = np.repeat([1, 2, 3, 5], Q // 4)
        name, final, grid, info = assign_pool((design, S, ks, {k: 1.0 for k in KS}, SEED, prior))
        u0, u1 = official(S, truth), official(final, truth)
        res[design] = {"rho_hat": info["rho_hat"], "g_at_1": info["g_at_1"], "base": float(u0.mean()), "new": float(u1.mean()),
                       "grid_gain": {str(r): float(official(grid[r], truth).mean() - u0.mean()) for r in RHO_GRID}, "seconds": info["seconds"]}
        log("selftest", design, json.dumps(res[design]))
    ok = bool(res["with_replacement"]["rho_hat"] >= 0.5 and res["distinct"]["rho_hat"] <= 0.1
              and res["distinct"]["new"] > res["distinct"]["base"])
    log("selftest", "PASS" if ok else "FAIL")
    return ok, res


# ------------------------------------------------------------------------------------------------ pipeline data


def pooled(diff, design, player):
    grp = np.char.add(design.astype(str), player.astype(str))
    uniq, inv = np.unique(grp, return_inverse=True)
    s = np.bincount(inv, weights=diff, minlength=len(uniq)); n = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    idx = np.random.default_rng(POOL_SEED).integers(0, len(uniq), size=(POOL_B, len(uniq)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    return {"gain": float(diff.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "questions": int(len(diff))}


if __name__ == "__main__":
    if sys.argv[1:] != ["selftest"]:
        raise SystemExit("usage: soft_assign.py selftest")
    sys.exit(0 if selftest()[0] else 1)
