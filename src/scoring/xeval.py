#!/usr/bin/env python3
"""xtask step 2: baselines (v1, P4) and the five pre-registered levers on the meta-val pools.

Reads the xbuild output dir (--build). Writes <out>/xeval.json (aggregates only) and
<out>/levers.json (CV-chosen parameters of adopted levers, for step 3).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

CODE = Path(__file__).resolve().parent
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import t1rank  # noqa: E402

SIZES = (1, 2, 3, 5)
P4 = (("E3b", "sym0"), ("E4b", "tta"), ("E5b", "sym0"), ("E6b", "tta"), ("E7b", "tta"))
V1 = (("E3b", "sym0"), ("E4b", "sym0"), ("E5b", "sym0"))
R3_RULES = ("gauss0.5", "gauss0.8", "gauss1.0", "centered", "whitened")
R1_GRID = (0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2)
R4_GRID = (0, 0.25, 0.5, 0.75, 1)
R5_GRID = tuple(itertools.product((0, 0.1, 0.2, 0.3, 0.5), (0.02, 0.05, 0.1)))
NB_N = (1, 2, 3, 5, 10)
EPS = 1e-12


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), EPS)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Emb:
    def __init__(self, path):
        z = np.load(path)
        self.index = {k: i for i, k in enumerate(z["keys"].tolist())}
        self.valid = z["valid"]
        self.arr = {k: z[k] for k in z.files if k not in ("keys", "valid")}

    def get(self, keys, model, kind):
        name = f"{model}_{kind}" if f"{model}_{kind}" in self.arr else f"{model}_sym0"
        return self.arr[name][[self.index[k] for k in keys]].astype(np.float64)


def pool_arrays(pool, emb, members, colour_centre=False):
    """-> per member (cand_vecs, cand_owner, q_vecs, q_owner)."""
    ck, co, cc = [], [], []
    for i, c in enumerate(pool["candidates"]):
        ck += c["games"]
        co += [i] * len(c["games"])
        cc += c["colors"]
    qk, qo, qc = [], [], []
    for i, q in enumerate(pool["questions"]):
        qk += q["games"]
        qo += [i] * len(q["games"])
        qc += q["colors"]
    out = []
    cc, qc = np.array(cc), np.array(qc)
    for model, kind in members:
        cv = l2n(emb.get(ck, model, kind))
        qv = l2n(emb.get(qk, model, kind))
        if colour_centre:
            allv = np.concatenate([cv, qv])
            allc = np.concatenate([cc, qc])
            for col in "BW":
                mu = allv[allc == col].mean(0, keepdims=True)
                cv[cc == col] -= mu
                qv[qc == col] -= mu
            cv, qv = l2n(cv), l2n(qv)
        out.append((cv, np.array(co), qv, np.array(qo)))
    return out


def style_scores(arrs, n_c, n_q, rule="gauss0.5"):
    total = None
    for cv, co, qv, qo in arrs:
        if rule.startswith("gauss"):
            fit = t1rank.SupportFit(cv, co, n_c, need_whiten=False)
            fit._fit_whitener(l2n(cv), co, lam=float(rule[5:]))
            s = t1rank.query_scores(fit, qv, qo, n_q, aggregation="mean", rule="gaussian")
        else:
            fit = t1rank.SupportFit(cv, co, n_c, need_whiten=(rule == "whitened"))
            s = t1rank.query_scores(fit, qv, qo, n_q, aggregation="mean", rule=rule)
        total = s if total is None else total + s
    return total / len(arrs)


def zrow(s):
    return (s - s.mean(1, keepdims=True)) / np.maximum(s.std(1, keepdims=True), EPS)


def utility(scores, truth):
    r = t1rank.truth_rank0(scores, truth)
    return t1rank.official_from_rank0(r), r


def query_sim(arrs, n_q):
    s = None
    for _cv, _co, qv, qo in arrs:
        m, _ = t1rank.segment_mean(qv, qo, n_q)
        m = l2n(l2n(m) - l2n(m).mean(0, keepdims=True))
        t = m @ m.T
        s = t if s is None else s + t
    s = s / len(arrs)
    np.fill_diagonal(s, -np.inf)
    return s


def r5_apply(sz, qs, gamma, T):
    if gamma == 0:
        return sz
    idx = np.argpartition(-qs, 5, axis=1)[:, :5]
    sims = np.take_along_axis(qs, idx, 1)
    w = np.exp((sims - sims.max(1, keepdims=True)) / T)
    w /= w.sum(1, keepdims=True)
    return sz + gamma * np.einsum("qk,qkc->qc", w, sz[idx])


def r4_apply(sz, beta):
    if beta == 0:
        return sz
    m = (sz.sum(0, keepdims=True) - sz) / (len(sz) - 1)
    return sz - beta * m


# --------------------------------------------------------------------------- R1 head
def centred(ll):
    return ll - ll.mean(1, keepdims=True)


def fit_nb(fit, rng):
    ll = centred(fit["ll"].astype(np.float64))
    players = fit["player"]
    lab = fit["label"]
    uniq = np.unique(players)
    pos = {p: np.nonzero(players == p)[0] for p in uniq}
    X, Y, N = [], [], []
    for p in uniq:
        for n in NB_N:
            for _ in range(4):
                i = rng.choice(pos[p], size=n, replace=False)
                X.append(ll[i].sum(0))
                Y.append(lab[pos[p][0]])
                N.append(NB_N.index(n))
    X, Y, N = np.array(X), np.array(Y), np.array(N)
    pi = np.bincount(lab[[pos[p][0] for p in uniq]], minlength=10) / len(uniq)

    def f(t):
        b, tau = t[:10], t[10:]
        Z = b[None, :] + tau[N][:, None] * X
        Z -= Z.max(1, keepdims=True)
        lse = np.log(np.exp(Z).sum(1))
        return float(np.mean(lse - Z[np.arange(len(Y)), Y]))
    r = minimize(f, np.r_[np.log(pi + 1e-6), np.full(len(NB_N), 0.05)], method="L-BFGS-B")
    return {"b": r.x[:10], "tau": dict(zip(NB_N, r.x[10:])), "pi": pi, "nll": float(r.fun)}


def nb_post(head, ll_sum, n):
    tau = head["tau"][min(NB_N, key=lambda m: abs(m - n))]
    z = head["b"][None, :] + tau * ll_sum
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def rank_terms(pool, hsl, head):
    idx = hsl["index"]
    ll = hsl["ll"]
    pc = np.stack([nb_post(head, ll[[idx[g] for g in c["games"]]].sum(0, keepdims=True), len(c["games"]))[0]
                   for c in pool["candidates"]])
    pq = np.stack([nb_post(head, ll[[idx[g] for g in q["games"]]].sum(0, keepdims=True), len(q["games"]))[0]
                   for q in pool["questions"]])
    C = np.log(np.maximum((pq / head["pi"][None, :]) @ pc.T, 1e-300))
    return C, pq, pc


# --------------------------------------------------------------------------- bootstrap
def cluster_ci(diff, groups, reps, rng):
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq))
    bs = []
    for _ in range(reps):
        i = rng.integers(0, len(uniq), len(uniq))
        bs.append(sums[i].sum() / cnts[i].sum())
    return [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    t0 = time.time()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261114)
    pools = json.loads((args.build / "pools.json").read_text())["pools"]
    emb = Emb(args.build / "emb.npz")
    he = np.load(args.build / "hsl_eval.npz")
    hsl = {"index": {k: i for i, k in enumerate(he["keys"].tolist())}, "ll": centred(he["ll"].astype(np.float64))}
    head = fit_nb(np.load(args.build / "hsl_fit.npz"), rng)
    res = {"pools": len(pools), "nb_head": {"tau": {str(k): float(v) for k, v in head["tau"].items()}, "train_nll": head["nll"]}}
    log("nb head", json.dumps(res["nb_head"]))

    # ---------------------------------------------------------------- per-pool raw materials
    P = []
    for pool in pools:
        n_c, n_q = len(pool["candidates"]), len(pool["questions"])
        names = {c["player"]: i for i, c in enumerate(pool["candidates"])}
        truth = np.array([names[q["player"]] for q in pool["questions"]])
        a4 = pool_arrays(pool, emb, P4)
        a4c = pool_arrays(pool, emb, P4, colour_centre=True)
        rec = {"name": pool["name"], "design": pool["design"], "truth": truth,
               "k": np.array([q["k"] for q in pool["questions"]]),
               "player": np.array([q["player"] for q in pool["questions"]]),
               "s_v1": style_scores(pool_arrays(pool, emb, V1), n_c, n_q),
               "s": {rule: style_scores(a4, n_c, n_q, rule) for rule in R3_RULES},
               "s_cc": {rule: style_scores(a4c, n_c, n_q, rule) for rule in R3_RULES},
               "qsim": query_sim(a4, n_q)}
        C, pq, pc = rank_terms(pool, hsl, head)
        rec["C"] = C
        rec["head_q_exact"] = float(np.mean(pq.argmax(1) == np.array([q["label"] for q in pool["questions"]])))
        rec["head_c_exact"] = float(np.mean(pc.argmax(1) == np.array([c["label"] for c in pool["candidates"]])))
        rec["head_c_within1"] = float(np.mean(np.abs(pc.argmax(1) - np.array([c["label"] for c in pool["candidates"]])) <= 1))
        # colour condition of each question
        cand_cols = [c["colors"] for c in pool["candidates"]]
        cond = []
        for q, t in zip(pool["questions"], truth):
            qc = set(q["colors"])
            if len(qc) == 1:
                col = next(iter(qc))
                m = sum(x == col for x in cand_cols[t])
                cond.append(f"all{col}|cand_same_{'0' if m == 0 else '1-3' if m <= 3 else '4+'}")
            else:
                cond.append("mixed")
        rec["cond"] = np.array(cond)
        P.append(rec)
        log(f"pool {pool['name']} done")
    res["nb_head"]["eval_question_exact_mean"] = float(np.mean([p["head_q_exact"] for p in P]))
    res["nb_head"]["eval_candidate_exact_mean"] = float(np.mean([p["head_c_exact"] for p in P]))
    res["nb_head"]["eval_candidate_within1_mean"] = float(np.mean([p["head_c_within1"] for p in P]))

    d1 = [i for i, p in enumerate(P) if p["design"] == "D1"]
    d2 = [i for i, p in enumerate(P) if p["design"] == "D2"]

    def util_of(i, scores):
        return utility(scores, P[i]["truth"])[0]

    def summarize(u_by_pool, idx):
        u = np.concatenate([u_by_pool[i] for i in idx])
        k = np.concatenate([P[i]["k"] for i in idx])
        cond = np.concatenate([P[i]["cond"] for i in idx])
        out_ = {"all": float(u.mean()), **{f"k{s}": float(u[k == s].mean()) for s in SIZES}}
        out_["by_colour_condition"] = {c: [float(u[cond == c].mean()), int((cond == c).sum())] for c in sorted(set(cond))}
        return out_

    # ---------------------------------------------------------------- baselines
    base = {i: util_of(i, P[i]["s"]["gauss0.5"]) for i in range(len(P))}
    v1 = {i: util_of(i, P[i]["s_v1"]) for i in range(len(P))}
    res["baseline"] = {"P4": {"D1": summarize(base, d1), "D2": summarize(base, d2)},
                       "v1": {"D1": summarize(v1, d1), "D2": summarize(v1, d2)}}
    log("baselines", json.dumps({k: {d: v[d]["all"] for d in v} for k, v in res["baseline"].items()}))

    # ---------------------------------------------------------------- lever machinery (leave-one-pool-out over D1)
    def evaluate(make_scores, grid, name, extra_check_d2=False):
        """make_scores(i, theta) -> score matrix. CV: theta chosen on the other D1 pools by mean utility."""
        cache = {(i, th): util_of(i, make_scores(i, th)) for i in range(len(P)) for th in grid}
        u = {}
        chosen = {}
        for i in d1:
            others = [j for j in d1 if j != i]
            th = max(grid, key=lambda t: np.mean(np.concatenate([cache[(j, t)] for j in others])))
            u[i] = cache[(i, th)]
            chosen[P[i]["name"]] = th
        th_all = max(grid, key=lambda t: np.mean(np.concatenate([cache[(j, t)] for j in d1])))
        for i in d2:
            u[i] = cache[(i, th_all)]
        return u, chosen, th_all

    def gains(u, idx):
        diff = np.concatenate([u[i] - base[i] for i in idx])
        grp = np.concatenate([P[i]["player"] for i in idx])
        k = np.concatenate([P[i]["k"] for i in idx])
        g = {"gain": float(diff.mean()), "ci95": cluster_ci(diff, grp, args.boot, rng)}
        for s in SIZES:
            g[f"k{s}"] = {"gain": float(diff[k == s].mean()), "ci95": cluster_ci(diff[k == s], grp[k == s], args.boot, rng)}
        return g

    levers = {}
    # R1 rank compatibility, lambda per query size
    def r1_scores(i, lam_by_size):
        sz = zrow(P[i]["s"]["gauss0.5"])
        lam = np.array([lam_by_size[SIZES.index(k)] for k in P[i]["k"]])[:, None]
        return sz + lam * P[i]["C"]
    r1u, r1ch = {}, {}
    per_size = {}
    for si, s in enumerate(SIZES):
        def mk(i, lam, si=si):
            v = [0.0] * len(SIZES)
            v[si] = lam
            return r1_scores(i, v)
        per_size[s] = evaluate(mk, R1_GRID, f"R1k{s}")
    for i in range(len(P)):
        r1u[i] = np.zeros(len(P[i]["k"]))
        for si, s in enumerate(SIZES):
            m = P[i]["k"] == s
            r1u[i][m] = per_size[s][0][i][m]
    levers["R1"] = {"u": r1u, "chosen": {str(s): per_size[s][1] for s in SIZES},
                    "final": [per_size[s][2] for s in SIZES]}
    # R2 colour centring (no parameter)
    levers["R2"] = {"u": {i: util_of(i, P[i]["s_cc"]["gauss0.5"]) for i in range(len(P))}, "final": None}
    # R3 rule choice
    u, ch, fin = evaluate(lambda i, r: P[i]["s"][r], R3_RULES, "R3")
    levers["R3"] = {"u": u, "chosen": ch, "final": fin}
    # R4 hubness
    u, ch, fin = evaluate(lambda i, b: r4_apply(zrow(P[i]["s"]["gauss0.5"]), b), R4_GRID, "R4")
    levers["R4"] = {"u": u, "chosen": ch, "final": fin}
    # R5 query-query linking
    u, ch, fin = evaluate(lambda i, gt: r5_apply(zrow(P[i]["s"]["gauss0.5"]), P[i]["qsim"], *gt), R5_GRID, "R5")
    levers["R5"] = {"u": u, "chosen": {k: list(v) for k, v in ch.items()}, "final": list(fin)}
    res["levers"] = {}
    adopted = []
    for name, lv in levers.items():
        g1 = gains(lv["u"], d1)
        g2 = gains(lv["u"], d2)
        rec = {"D1": g1, "D2": g2, "final_param": lv["final"], "cv_chosen": lv.get("chosen"),
               "D1_level": summarize(lv["u"], d1)["all"], "D2_level": summarize(lv["u"], d2)["all"]}
        ok = g1["ci95"][0] > 0 and (name != "R5" or g2["gain"] >= 0)
        rec["adopted"] = bool(ok)
        if ok:
            adopted.append(name)
        res["levers"][name] = rec
        log(name, json.dumps({k: rec[k] for k in ("D1_level", "adopted")}), json.dumps(g1)[:300])

    # ---------------------------------------------------------------- combination of adopted levers
    res["adopted"] = adopted
    combo = None
    if len(adopted) >= 2:
        order = [x for x in ("R2", "R3", "R4", "R1", "R5") if x in adopted]

        def combo_scores(i, params):
            rule = params.get("R3", "gauss0.5")
            s = (P[i]["s_cc"] if "R2" in order else P[i]["s"])[rule]
            sz = zrow(s)
            if "R4" in order:
                sz = r4_apply(sz, params.get("R4", 0))
            if "R1" in order:
                lam_v = params.get("R1", [0.0] * len(SIZES))
                lam = np.array([lam_v[SIZES.index(k)] for k in P[i]["k"]])[:, None]
                sz = sz + lam * P[i]["C"]
            if "R5" in order:
                sz = r5_apply(sz, P[i]["qsim"], *params.get("R5", (0, 0.05)))
            return sz

        def choose(train_idx):
            params = {}
            grids = {"R3": R3_RULES, "R4": R4_GRID, "R5": R5_GRID}
            for lv in order:
                if lv == "R2":
                    continue
                if lv == "R1":
                    lam = [0.0] * len(SIZES)
                    for si in range(len(SIZES)):
                        best = None
                        for v in R1_GRID:
                            lam_t = list(lam)
                            lam_t[si] = v
                            pt = dict(params, R1=lam_t)
                            val = np.mean(np.concatenate([util_of(j, combo_scores(j, pt)) for j in train_idx]))
                            if best is None or val > best[0]:
                                best = (val, v)
                        lam[si] = best[1]
                    params["R1"] = lam
                else:
                    params[lv] = max(grids[lv], key=lambda v: np.mean(np.concatenate(
                        [util_of(j, combo_scores(j, dict(params, **{lv: v}))) for j in train_idx])))
            return params
        u = {}
        for i in d1:
            u[i] = util_of(i, combo_scores(i, choose([j for j in d1 if j != i])))
        final = choose(d1)
        for i in d2:
            u[i] = util_of(i, combo_scores(i, final))
        combo = {"order": order, "final_params": final, "D1": gains(u, d1), "D2": gains(u, d2),
                 "D1_level": summarize(u, d1)["all"]}
        combo["adopted"] = combo["D1"]["ci95"][0] > 0
        res["combination"] = combo
        log("combo", json.dumps({k: combo[k] for k in ("order", "D1_level", "adopted")}), json.dumps(combo["D1"])[:300])

    # ---------------------------------------------------------------- label-free diagnostic: top-1 concentration
    def concentration(scores):
        top = np.argmax(scores, axis=1)
        c = Counter(top.tolist())
        return {"distinct_top1": len(c), "max_mult": max(c.values()), "mults>=3": int(sum(v >= 3 for v in c.values()))}
    res["top1_concentration_P4"] = {P[i]["name"]: concentration(P[i]["s"]["gauss0.5"]) for i in range(len(P))}
    real = json.loads((args.build / "real_sets.json").read_text())
    res["real_P4"] = {}
    for pname, rp in real.items():
        n_c, n_q = len(rp["candidates"]), len(rp["questions"])
        s = style_scores(pool_arrays(rp, emb, P4), n_c, n_q, "gauss0.5")
        sz = zrow(s)
        top2 = np.sort(sz, axis=1)[:, -2:]
        k = np.array([q["k"] for q in rp["questions"]])
        res["real_P4"][pname] = {"concentration": concentration(s),
                                 "top1_z_margin_q50_by_k": {str(x): float(np.median((top2[:, 1] - top2[:, 0])[k == x])) for x in SIZES}}
    res["eval_P4_top1_z_margin_q50_by_k"] = {}
    for d, idx in (("D1", d1), ("D2", d2)):
        mm = defaultdict(list)
        for i in idx:
            sz = zrow(P[i]["s"]["gauss0.5"])
            t2 = np.sort(sz, axis=1)[:, -2:]
            for x in SIZES:
                mm[x] += (t2[:, 1] - t2[:, 0])[P[i]["k"] == x].tolist()
        res["eval_P4_top1_z_margin_q50_by_k"][d] = {str(x): float(np.median(mm[x])) for x in SIZES}
    # export what step 3 needs
    sel = {"adopted": adopted, "combination": combo, "levers": {n: res["levers"][n]["final_param"] for n in levers},
           "nb_head": {"b": head["b"].tolist(), "tau": {str(k): float(v) for k, v in head["tau"].items()},
                       "pi": head["pi"].tolist()}}
    (out / "levers.json").write_text(json.dumps(sel, indent=1, default=str) + "\n")
    res["wall_seconds"] = time.time() - t0
    (out / "xeval.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    log("done")


if __name__ == "__main__":
    main()
