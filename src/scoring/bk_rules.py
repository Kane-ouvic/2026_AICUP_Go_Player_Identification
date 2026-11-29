#!/usr/bin/env python3
"""Back-end study (PLAN.md): scoring rules B1 / B2 / B3 and the F1 fusion. Pure numpy/scipy, no I/O.

All functions take the per-member arrays of `xeval.pool_arrays` (cv, co, qv, qo) or derived quantities and return
(questions x candidates) score matrices. The current whitener / per-candidate variances come from
`t1rank.SupportFit._fit_whitener` exactly as `xeval.style_scores(..., "gauss0.5")` builds them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import t1rank  # noqa: E402

W_FLOOR_REL = 1e-6   # B1: W eigenvalues floored at this times their mean (numerical only)
PSI_FLOOR = 1e-6     # between/within eigenvalues floored here (B1, B2, B3)
GAUSS_LAM = 0.5      # "gauss0.5"


def l2n(x):
    return t1rank.l2n(x)


# --------------------------------------------------------------------------- statistics
def mom(X, owner):
    """Moment estimator of the two-covariance model on (possibly transformed) game vectors X grouped by owner."""
    owner = np.asarray(owner)
    P = int(owner.max()) + 1
    m, counts = t1rank.segment_mean(X, owner, P)
    mu = m.mean(0)
    R = X - m[owner]
    W = R.T @ R / float(len(X) - P)
    D = m - mu
    Sb = D.T @ D / float(P - 1)
    inv_n = float(np.mean(1.0 / counts))
    B = Sb - inv_n * W
    return {"mu": mu, "W": 0.5 * (W + W.T), "Sb": 0.5 * (Sb + Sb.T), "B": 0.5 * (B + B.T), "inv_n": inv_n,
            "players": P, "games": int(len(X))}


def psi_summary(psi_raw, psi):
    q = np.quantile(psi, [0.0, 0.1, 0.5, 0.9, 1.0])
    return {"floored": int(np.sum(psi_raw < PSI_FLOOR)), "q0_10_50_90_100": [float(x) for x in q],
            "frac_below_0.1": float(np.mean(psi < 0.1)), "mean_shrink_c_n10": float(np.mean(10 * psi / (10 * psi + 1)))}


# --------------------------------------------------------------------------- PLDA LLR (diagonalised)
def plda_llr(a, n, q, k, psi):
    """Two-covariance multi-session LLR in a basis where W = I and B = diag(psi).
    a: (C, d) candidate set means, n: (C,) their game counts, q: (Q, d) question set means, k: (Q,) counts.
    LLR = sum_j log N(q_j; c_j a_j, s_j) - log N(q_j; 0, psi_j + 1/k), c = n psi/(n psi + 1), s = psi/(n psi + 1) + 1/k."""
    a, q = np.asarray(a, np.float64), np.asarray(q, np.float64)
    n, k = np.asarray(n, np.float64), np.asarray(k, np.float64)
    out = np.empty((len(q), len(a)))
    npsi = n[:, None] * psi[None, :]
    c = npsi / (npsi + 1.0)
    ca = c * a
    for kk in np.unique(k):
        rows = np.nonzero(k == kk)[0]
        qq = q[rows]
        s = psi[None, :] / (npsi + 1.0) + 1.0 / kk
        inv_s = 1.0 / s
        vd = psi + 1.0 / kk
        t = -0.5 * ((qq * qq) @ inv_s.T - 2.0 * (qq @ (ca * inv_s).T) + np.sum(ca * ca * inv_s, axis=1)[None, :])
        t -= 0.5 * np.sum(np.log(s), axis=1)[None, :]
        t += 0.5 * ((qq * qq) @ (1.0 / vd))[:, None] + 0.5 * float(np.sum(np.log(vd)))
        out[rows] = t
    return out


def b1_transform(W, B):
    """T with T^T W T = I (floored) and T^T B T = diag(psi)."""
    lam, V = np.linalg.eigh(W)
    floor = W_FLOOR_REL * float(lam.mean())
    w_floored = int(np.sum(lam < floor))
    lam = np.maximum(lam, floor)
    A = V / np.sqrt(lam)[None, :]
    M = A.T @ B @ A
    psi_raw, U = np.linalg.eigh(0.5 * (M + M.T))
    psi = np.maximum(psi_raw, PSI_FLOOR)
    return A @ U, psi, psi_raw, w_floored


def b1_scores(cv, co, qv, qo, n_c, n_q, oop_x, oop_owner):
    st = mom(l2n(oop_x), oop_owner)
    T, psi, psi_raw, wf = b1_transform(st["W"], st["B"])
    cm, cn = t1rank.segment_mean(l2n(cv), co, n_c)
    qm, qn = t1rank.segment_mean(l2n(qv), qo, n_q)
    s = plda_llr((cm - st["mu"]) @ T, cn, (qm - st["mu"]) @ T, qn, psi)
    diag = dict(psi_summary(psi_raw, psi), W_floored=wf, oop_players=st["players"], oop_games=st["games"],
                oop_mean_inv_n=st["inv_n"])
    return s, diag


# --------------------------------------------------------------------------- B2 / B3 (current whitener)
def gauss_fit(cv, co, n_c):
    """The pool's current whitener + per-candidate shrunk diagonal Gaussians (as xeval.style_scores 'gauss0.5')."""
    fit = t1rank.SupportFit(cv, co, n_c, need_whiten=False)
    fit._fit_whitener(l2n(cv), co, lam=GAUSS_LAM)
    return fit


def b2_prior(fit, oop_x, oop_owner):
    """Between-player covariance of out-of-pool players in the pool's whitened space (W term: their own W in z)."""
    st = mom(fit.whiten(l2n(oop_x)), oop_owner)
    psi_raw, U = np.linalg.eigh(st["B"])
    psi = np.maximum(psi_raw, PSI_FLOOR)
    diag = dict(psi_summary(psi_raw, psi), oop_W_z_mean_diag=float(np.mean(np.diag(st["W"]))),
                oop_Sb_z_mean_diag=float(np.mean(np.diag(st["Sb"]))), oop_players=st["players"], oop_games=st["games"])
    return psi, U, diag


def b2_core(c_mean_z, c_n, zq, qo, n_q, psi, U):
    qm, qn = t1rank.segment_mean(zq, qo, n_q)
    return plda_llr(c_mean_z @ U, c_n, qm @ U, qn, psi)


def b3_posterior(Bz, mu, var, n):
    """Posterior of candidate means: prior N(0, Bz), sample means mu (C, d) of n games with noise diag(var)/n.
    -> mhat (C, d), V (C, d, d)."""
    d = Bz.shape[0]
    idx = np.arange(d)
    M = np.repeat(Bz[None], len(mu), axis=0)
    M[:, idx, idx] += var / n[:, None]
    X = np.linalg.solve(M, np.broadcast_to(Bz, M.shape))          # M^-1 Bz
    mhat = np.einsum("cji,cj->ci", X, mu)                          # Bz M^-1 mu = X^T mu
    V = Bz[None] - np.matmul(Bz[None], X)
    V = 0.5 * (V + V.transpose(0, 2, 1))
    return mhat, V


def b3_core(mu, var, n, zq, qo, n_q, Bz, chunk=100):
    """Joint predictive log-likelihood of each question's k games under each candidate (row constants dropped)."""
    d = mu.shape[1]
    idx = np.arange(d)
    qm, qn = t1rank.segment_mean(zq, qo, n_q)
    sq = np.zeros((n_q, d))
    np.add.at(sq, qo, (zq - qm[qo]) ** 2)
    logvar = np.log(var)
    out = -0.5 * (sq @ (1.0 / var).T) - 0.5 * (qn - 1.0)[:, None] * logvar.sum(1)[None, :]
    ks = np.unique(qn)
    rows_k = {kk: np.nonzero(qn == kk)[0] for kk in ks}
    for c0 in range(0, len(mu), chunk):
        ch = np.arange(c0, min(c0 + chunk, len(mu)))
        mhat, V = b3_posterior(Bz, mu[ch], var[ch], n[ch])
        for kk in ks:
            rows = rows_k[kk]
            C = V.copy()
            C[:, idx, idx] += var[ch] / kk
            L = np.linalg.cholesky(C)
            logdet = 2.0 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1)
            quad = np.empty((len(ch), len(rows)))
            for j in range(len(ch)):
                Y = solve_triangular(L[j], (qm[rows] - mhat[j][None, :]).T, lower=True, check_finite=False)
                quad[j] = np.sum(Y * Y, axis=0)
            out[np.ix_(rows, ch)] += (-0.5 * quad - 0.5 * logdet[:, None]).T
    return out


def b23_scores(cv, co, qv, qo, n_c, n_q, oop_x, oop_owner, want=("B2", "B3")):
    fit = gauss_fit(cv, co, n_c)
    psi, U, diag = b2_prior(fit, oop_x, oop_owner)
    zq = fit.whiten(l2n(qv))
    res = {}
    if "B2" in want:
        res["B2"] = b2_core(fit.g_mu, fit.counts, zq, qo, n_q, psi, U)
    if "B3" in want:
        Bz = (U * psi[None, :]) @ U.T
        res["B3"] = b3_core(fit.g_mu, fit.g_var, fit.counts, zq, qo, n_q, Bz)
        diag["g_var_mean"] = float(np.mean(fit.g_var))
        diag["post_var_mean_diag_n10"] = float(np.mean(psi / (10 * psi + 1)))  # homoscedastic W = I reference
    return res, diag


# --------------------------------------------------------------------------- F1 fusion
def f1_loss_grad(w, Zs, truths):
    tot, g, nq = 0.0, np.zeros(len(w)), 0
    for Z, t in zip(Zs, truths):
        S = np.tensordot(w, Z, axes=1)
        mx = S.max(1, keepdims=True)
        E = np.exp(S - mx)
        den = E.sum(1, keepdims=True)
        Pm = E / den
        r = np.arange(len(t))
        tot += float(np.sum(mx[:, 0] + np.log(den[:, 0]) - S[r, t]))
        g += np.einsum("mqc,qc->m", Z, Pm) - Z[:, r, t].sum(1)
        nq += len(t)
    return tot / nq, g / nq


def f1_fit(Zs, truths, maxiter=1000):
    """Non-negative member weights for row-z-scored member scores (list of (M, Q, C) arrays), softmax CE."""
    M = Zs[0].shape[0]
    r = minimize(f1_loss_grad, np.ones(M), args=(Zs, truths), jac=True, method="L-BFGS-B",
                 bounds=[(0.0, None)] * M, options={"maxiter": maxiter})
    return np.asarray(r.x, np.float64), {"loss": float(r.fun), "nit": int(r.nit), "success": bool(r.success),
                                         "message": str(r.message)}
