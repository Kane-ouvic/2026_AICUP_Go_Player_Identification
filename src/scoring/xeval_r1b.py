#!/usr/bin/env python3
"""xtask R1b (pre-registered in PLAN.md): rank posteriors with opponent evidence, compared with the
current R1 on the same meta-val pools. Aggregates only -> <out>/r1b.json; heads -> <out>/r1b_heads.npz.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import xeval as XE  # noqa: E402
import gopaths as GP  # noqa: E402

DENSE = GP.path("rank_groups")
XFIT = GP.path("rank_work") / "feats_xfit"
INDEX = GP.path("index_db")
GROUPS = ("expand", "expand2", "expand3", "expand4")
CLASSES = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
NB_N = (1, 2, 3, 5, 10)
LAM_REG = (1e-4, 1e-3, 1e-2)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_game(path):
    with np.load(path, allow_pickle=False) as z:
        t = z["is_target"]
        lp = z["logp"].astype(np.float64)
        return lp[t].sum(0), int(t.sum()), lp[~t].sum(0), int((~t).sum())


def cen(v):
    return v - v.mean(-1, keepdims=True)


def nearest_n(n):
    return min(NB_N, key=lambda m: abs(m - n))


def set_feats(F, keys, drop_hd1):
    lt = sum(F[k]["lt"] for k in keys)
    lo = sum(F[k]["lo"] for k in keys if not (drop_hd1 and F[k]["hd"] == 1)) if any(
        not (drop_hd1 and F[k]["hd"] == 1) for k in keys) else np.zeros(10)
    nt = sum(F[k]["nt"] for k in keys)
    no = sum(F[k]["no"] for k in keys if not (drop_hd1 and F[k]["hd"] == 1))
    return lt, lo, nt, no


def lr_vec(lt, lo, nt, no):
    return np.r_[lt / 100.0, lo / 100.0, lt / max(nt, 1), lo / max(no, 1), np.log(max(nt, 1)), np.log1p(no)]


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def fit_lr(X, y, lam, maxiter=400):
    n, d = X.shape
    Xb = np.c_[X, np.ones(n)]
    Y = np.eye(10)[y]

    def f(th):
        W = th.reshape(d + 1, 10)
        Z = Xb @ W
        Z -= Z.max(1, keepdims=True)
        lse = np.log(np.exp(Z).sum(1))
        P = np.exp(Z - lse[:, None])
        loss = np.mean(lse - (Z * Y).sum(1)) + lam * np.sum(W[:-1] ** 2)
        G = Xb.T @ (P - Y) / n
        G[:-1] += 2 * lam * W[:-1]
        return loss, G.ravel()
    return minimize(f, np.zeros((d + 1) * 10), jac=True, method="L-BFGS-B", options={"maxiter": maxiter}).x.reshape(d + 1, 10)


class NBHead:
    def __init__(self, sets, drop):
        self.drop = drop
        LT, LO, Y, N = [], [], [], []
        for lt, lo, nt, no, y, n in sets:
            LT.append(lt)
            LO.append(lo)
            Y.append(y)
            N.append(NB_N.index(n))
        LT, LO, Y, N = np.array(LT), np.array(LO), np.array(Y), np.array(N)
        self.pi = np.bincount(Y, minlength=10) / len(Y)

        def f(t):
            b, tt, to = t[:10], t[10:15], t[15:20]
            Z = b[None, :] + tt[N][:, None] * LT + to[N][:, None] * LO
            Z -= Z.max(1, keepdims=True)
            return float(np.mean(np.log(np.exp(Z).sum(1)) - Z[np.arange(len(Y)), Y]))
        r = minimize(f, np.r_[np.log(self.pi + 1e-6), np.full(5, 0.05), np.full(5, 0.05)], method="L-BFGS-B")
        self.b, self.tt, self.to = r.x[:10], dict(zip(NB_N, r.x[10:15])), dict(zip(NB_N, r.x[15:20]))

    def post(self, lt, lo, nt, no, n):
        m = nearest_n(n)
        return softmax(self.b + self.tt[m] * lt + self.to[m] * lo)


class LRHead:
    def __init__(self, sets, drop, rng):
        self.drop = drop
        self.h = {}
        Y_all = np.array([s[4] for s in sets])
        self.pi = np.bincount(Y_all, minlength=10) / len(Y_all)
        self.chosen = {}
        for n in NB_N:
            S = [s for s in sets if s[5] == n]
            X = np.array([lr_vec(*s[:4]) for s in S])
            y = np.array([s[4] for s in S])
            g = np.array([s[6] for s in S])
            mu, sd = X.mean(0), X.std(0) + 1e-9
            Xs = (X - mu) / sd
            folds = np.array([int(hashlib.sha256(str(p).encode()).hexdigest(), 16) % 3 for p in g])
            cv = {}
            for lam in LAM_REG:
                tot = 0.0
                for f in range(3):
                    W = fit_lr(Xs[folds != f], y[folds != f], lam)
                    P = softmax(np.c_[Xs[folds == f], np.ones((folds == f).sum())] @ W)
                    tot += -np.sum(np.log(np.maximum(P[np.arange(len(P)), y[folds == f]], 1e-300)))
                cv[lam] = tot / len(y)
            lam = min(cv, key=cv.get)
            self.chosen[n] = (lam, cv)
            self.h[n] = (mu, sd, fit_lr(Xs, y, lam))

    def post(self, lt, lo, nt, no, n):
        mu, sd, W = self.h[nearest_n(n)]
        x = (lr_vec(lt, lo, nt, no) - mu) / sd
        return softmax(np.r_[x, 1.0] @ W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--levers", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(20261117)
    pools = json.loads((args.build / "pools.json").read_text())["pools"]
    emb = XE.Emb(args.build / "emb.npz")
    lev = json.loads(args.levers.read_text())
    # ---------------------------------------------------------------- per-game features (both sides)
    info, by_player = {}, {}
    for g in GROUPS:
        for e in json.loads((DENSE / g / "index" / "games.json").read_text()):
            _tr, fi, ri = e["game_key"].split("-")
            gk = f"tr:train_{CLASSES[int(fi)]}.csv:{int(ri) - 1}"
            p = XFIT / g / f"{e['game_key']}.npz"
            info[gk] = (p, int(e["hd"]), int(e["label"]), e["player_id"])
            by_player.setdefault(e["player_id"], []).append(gk)
    with closing(sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)) as con:
        split = dict(con.execute("SELECT player_id, split FROM players"))
    eval_keys = sorted({g for p in pools for c in p["candidates"] for g in c["games"]} |
                       {g for p in pools for q in p["questions"] for g in q["games"]})
    eval_players = {c["player"] for p in pools for c in p["candidates"]}
    tr = sorted(p for p, gs in by_player.items() if split.get(p) == "train" and p not in eval_players and len(gs) >= 20)
    head_players = [tr[int(i)] for i in rng.choice(len(tr), size=min(3000, len(tr)), replace=False)]
    head_games = {}
    for p in head_players:
        gs = sorted(set(by_player[p]))
        if len(gs) >= 20:
            head_games[p] = [gs[int(i)] for i in rng.choice(len(gs), size=20, replace=False)]
    need = eval_keys + [g for gs in head_games.values() for g in gs]
    with cf.ThreadPoolExecutor(24) as ex:
        loaded = list(ex.map(lambda k: load_game(info[k][0]), need))
    F = {k: {"lt": cen(a), "nt": b, "lo": cen(c), "no": d, "hd": info[k][1]} for k, (a, b, c, d) in zip(need, loaded)}
    log(f"features: eval {len(eval_keys)}, head players {len(head_games)}")

    def make_sets(drop):
        sets = []
        for p, gs in head_games.items():
            y = info[gs[0]][2]
            for n in NB_N:
                for _ in range(4):
                    ks = [gs[int(i)] for i in rng.choice(len(gs), size=n, replace=False)]
                    sets.append((*set_feats(F, ks, drop), y, n, p))
        return sets
    sets0 = make_sets(False)
    sets1 = make_sets(True)
    heads = {"nb": NBHead([s[:6] for s in sets0], False), "lr": LRHead(sets0, False, rng)}
    log("heads fitted", json.dumps({"nb_tt": heads["nb"].tt, "nb_to": heads["nb"].to,
                                    "lr_lambda": {n: v[0] for n, v in heads["lr"].chosen.items()}}))

    # current R1 head (exactly as in the submission)
    r1 = {"b": np.array(lev["nb_head"]["b"]), "tau": {int(k): v for k, v in lev["nb_head"]["tau"].items()},
          "pi": np.array(lev["nb_head"]["pi"])}

    def r1_post(keys):
        lt = sum(F[k]["lt"] for k in keys)
        return XE.nb_post(r1, lt[None, :], len(keys))[0]

    # ---------------------------------------------------------------- per-pool materials
    P = []
    for pool in pools:
        names = {c["player"]: i for i, c in enumerate(pool["candidates"])}
        rec = {"design": pool["design"], "name": pool["name"], "truth": np.array([names[q["player"]] for q in pool["questions"]]),
               "k": np.array([q["k"] for q in pool["questions"]]), "player": np.array([q["player"] for q in pool["questions"]]),
               "qlab": np.array([q["label"] for q in pool["questions"]]), "clab": np.array([c["label"] for c in pool["candidates"]]),
               "sz": XE.zrow(XE.style_scores(XE.pool_arrays(pool, emb, XE.P4), len(names), len(pool["questions"]), "gauss0.5")),
               "pool": pool}
        P.append(rec)
    log("style scores done")

    def posts(rec, variant):
        pool = rec["pool"]
        if variant == "R1":
            pc = np.stack([r1_post(c["games"]) for c in pool["candidates"]])
            pq = np.stack([r1_post(q["games"]) for q in pool["questions"]])
            return pc, pq, r1["pi"]
        head = heads[variant]
        pc = np.stack([head.post(*set_feats(F, c["games"], head.drop), len(c["games"])) for c in pool["candidates"]])
        pq = np.stack([head.post(*set_feats(F, q["games"], head.drop), len(q["games"])) for q in pool["questions"]])
        return pc, pq, head.pi

    d1 = [i for i, r in enumerate(P) if r["design"] == "D1"]
    d2 = [i for i, r in enumerate(P) if r["design"] == "D2"]

    def evaluate(variant):
        C, acc = {}, {"cand_exact": [], "cand_within1": [], **{f"q{s}_exact": [] for s in XE.SIZES},
                       **{f"q{s}_within1": [] for s in XE.SIZES}}
        for i, rec in enumerate(P):
            pc, pq, pi = posts(rec, variant)
            C[i] = np.log(np.maximum((pq / pi[None, :]) @ pc.T, 1e-300))
            acc["cand_exact"].append(np.mean(pc.argmax(1) == rec["clab"]))
            acc["cand_within1"].append(np.mean(np.abs(pc.argmax(1) - rec["clab"]) <= 1))
            for s in XE.SIZES:
                m = rec["k"] == s
                acc[f"q{s}_exact"].append(np.mean(pq[m].argmax(1) == rec["qlab"][m]))
                acc[f"q{s}_within1"].append(np.mean(np.abs(pq[m].argmax(1) - rec["qlab"][m]) <= 1))
        cache = {}
        for i, rec in enumerate(P):
            for lam in XE.R1_GRID:
                cache[(i, lam)] = XE.utility(rec["sz"] + lam * C[i], rec["truth"])[0]
        u, chosen, final = {}, {}, []
        for s in XE.SIZES:
            for i in d1:
                others = [j for j in d1 if j != i]
                lam = max(XE.R1_GRID, key=lambda l: np.mean(np.concatenate([cache[(j, l)][P[j]["k"] == s] for j in others])))
                u.setdefault(i, np.zeros(len(P[i]["k"])))
                m = P[i]["k"] == s
                u[i][m] = cache[(i, lam)][m]
                chosen.setdefault(s, []).append(lam)
            lam_all = max(XE.R1_GRID, key=lambda l: np.mean(np.concatenate([cache[(j, l)][P[j]["k"] == s] for j in d1])))
            final.append(lam_all)
            for i in d2:
                u.setdefault(i, np.zeros(len(P[i]["k"])))
                m = P[i]["k"] == s
                u[i][m] = cache[(i, lam_all)][m]
        return u, {k: float(np.mean(v)) for k, v in acc.items()}, chosen, final

    res = {"head_players": len(head_games)}
    U, ACC = {}, {}
    for v in ("R1", "nb", "lr"):
        U[v], ACC[v], ch, fin = evaluate(v)
        res[v] = {"rank_accuracy": ACC[v], "lambda_final": fin, "lambda_cv": {str(s): c for s, c in ch.items()}}
        log(v, json.dumps(ACC[v]))

    def gain(v, idx):
        diff = np.concatenate([U[v][i] - U["R1"][i] for i in idx])
        grp = np.concatenate([P[i]["player"] for i in idx])
        k = np.concatenate([P[i]["k"] for i in idx])
        g = {"gain": float(diff.mean()), "ci95": XE.cluster_ci(diff, grp, args.boot, rng),
             "level": float(np.mean(np.concatenate([U[v][i] for i in idx])))}
        for s in XE.SIZES:
            g[f"k{s}"] = {"gain": float(diff[k == s].mean()), "ci95": XE.cluster_ci(diff[k == s], grp[k == s], args.boot, rng)}
        return g
    res["R1"]["level_D1"] = float(np.mean(np.concatenate([U["R1"][i] for i in d1])))
    res["R1"]["level_D2"] = float(np.mean(np.concatenate([U["R1"][i] for i in d2])))
    for v in ("nb", "lr"):
        res[v]["vs_R1_D1"] = gain(v, d1)
        res[v]["vs_R1_D2"] = gain(v, d2)
    better = max(("nb", "lr"), key=lambda v: res[v]["vs_R1_D1"]["gain"])
    if better == "nb":
        heads["hd"] = NBHead([s[:6] for s in sets1], True)
    else:
        heads["hd"] = LRHead(sets1, True, rng)
    U["hd"], ACC["hd"], ch, fin = evaluate("hd")
    res["hd"] = {"base": better, "rank_accuracy": ACC["hd"], "lambda_final": fin, "lambda_cv": {str(s): c for s, c in ch.items()},
                 "vs_R1_D1": gain("hd", d1), "vs_R1_D2": gain("hd", d2)}
    log("hd", json.dumps(ACC["hd"]))
    best = max(("nb", "lr", "hd"), key=lambda v: res[v]["vs_R1_D1"]["gain"])
    ok = res[best]["vs_R1_D1"]["ci95"][0] > 0 and res[best]["vs_R1_D2"]["gain"] >= 0
    res["decision"] = {"best": best, "adopted": bool(ok)}
    # export heads for the real-set build
    exp = {"best": best, "drop_hd1": bool(heads[best].drop), "lambda_final": res[best]["lambda_final"],
           "type": "nb" if isinstance(heads[best], NBHead) else "lr", "pi": heads[best].pi.tolist()}
    if exp["type"] == "nb":
        exp.update(b=heads[best].b.tolist(), tt={str(k): v for k, v in heads[best].tt.items()},
                   to={str(k): v for k, v in heads[best].to.items()})
    else:
        exp["lr"] = {str(n): {"mu": mu.tolist(), "sd": sd.tolist(), "W": W.tolist()} for n, (mu, sd, W) in heads[best].h.items()}
    (out / "r1b_head.json").write_text(json.dumps(exp) + "\n")
    res["wall_seconds"] = time.time() - t0
    (out / "r1b.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    log("decision", json.dumps(res["decision"]), json.dumps({v: {k: res[v][f"vs_R1_{k}"]["gain"] for k in ("D1", "D2")} for v in ("nb", "lr", "hd")}))


if __name__ == "__main__":
    main()
