#!/usr/bin/env python3
"""xtask R6 (pre-registered in PLAN.md): LightGBM pair verifier on HumanSL set features, added to
z(P4) + lambda1*C_R1x. Aggregates only -> <out>/r6.json; model -> <out>/r6_model.txt.
Requires lightgbm.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import xeval as XE  # noqa: E402
import xeval_r1b as RB  # noqa: E402

L2_GRID = (0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
PARAMS = {"objective": "binary", "num_leaves": 31, "learning_rate": 0.05, "feature_fraction": 0.8,
          "bagging_fraction": 0.8, "bagging_freq": 1, "min_data_in_leaf": 50, "seed": 1, "verbose": -1, "num_threads": 12}
ROUNDS = 400


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def head_post(H, lt, lo, nt, no, n):
    m = str(min(RB.NB_N, key=lambda x: abs(x - n)))
    if H["type"] == "nb":
        return softmax(np.array(H["b"]) + H["tt"][m] * lt + H["to"][m] * lo)
    h = H["lr"][m]
    x = (RB.lr_vec(lt, lo, nt, no) - np.array(h["mu"])) / np.array(h["sd"])
    return softmax(np.r_[x, 1.0] @ np.array(h["W"]))


def set_stats(F, keys):
    """Per-set feature vector + the pieces pair features need."""
    lt = np.array([F[k]["lt"] for k in keys])
    lo = np.array([F[k]["lo"] for k in keys])
    nt = np.array([F[k]["nt"] for k in keys], float)
    no = np.array([F[k]["no"] for k in keys], float)
    mt = lt.sum(0) / max(nt.sum(), 1)
    mo = lo.sum(0) / max(no.sum(), 1)
    pt = lt / np.maximum(nt[:, None], 1)
    po = lo / np.maximum(no[:, None], 1)
    dt = pt.std(0) if len(keys) > 1 else np.zeros(10)
    do = po.std(0) if len(keys) > 1 else np.zeros(10)
    nb = sum(F[k]["col"] == "B" for k in keys)
    nh = sum(F[k]["hd"] == 1 for k in keys)
    own = np.r_[mt, mo, dt, do, len(keys), nt.sum(), no.sum(), nb, nh]
    return {"mt": mt, "mo": mo, "own": own, "nb": nb, "n": len(keys)}


def pair_matrix(Q, C, CR1, CR1b):
    """Q: list of set stats (questions), C: list (candidates) -> (|Q|*|C|, d) float32."""
    mtq = np.stack([q["mt"] for q in Q]); moq = np.stack([q["mo"] for q in Q])
    mtc = np.stack([c["mt"] for c in C]); moc = np.stack([c["mo"] for c in C])
    oq = np.stack([q["own"] for q in Q]); oc = np.stack([c["own"] for c in C])
    nq, nc = len(Q), len(C)
    qb = np.array([q["nb"] / q["n"] for q in Q])[:, None]
    cb = np.array([c["nb"] / c["n"] for c in C])[None, :]
    same_col = qb * cb + (1 - qb) * (1 - cb)
    parts = [np.abs(mtq[:, None] - mtc[None]), np.abs(moq[:, None] - moc[None]), mtq[:, None] * mtc[None],
             np.abs(mtq[:, None] - moc[None]), np.abs(moq[:, None] - mtc[None]),
             CR1[:, :, None], CR1b[:, :, None], same_col[:, :, None],
             np.broadcast_to(oq[:, None], (nq, nc, oq.shape[1])), np.broadcast_to(oc[None], (nq, nc, oc.shape[1]))]
    return np.concatenate(parts, axis=2).reshape(nq * nc, -1).astype(np.float32)


def compat(H_or_r1, pq, pc, pi):
    return np.log(np.maximum((pq / pi[None, :]) @ pc.T, 1e-300))


def main():
    import lightgbm as lgb
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--levers", type=Path, required=True)
    ap.add_argument("--r1b", type=Path, required=True, help="xr1b output dir (r1b_head.json, r1b.json)")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(20261118)
    pools = json.loads((args.build / "pools.json").read_text())["pools"]
    emb = XE.Emb(args.build / "emb.npz")
    lev = json.loads(args.levers.read_text())
    Hb = json.loads((args.r1b / "r1b_head.json").read_text())
    r1b_res = json.loads((args.r1b / "r1b.json").read_text())
    r1b_adopted = r1b_res["decision"]["adopted"]
    r1 = {"b": np.array(lev["nb_head"]["b"]), "tau": {int(k): v for k, v in lev["nb_head"]["tau"].items()}, "pi": np.array(lev["nb_head"]["pi"])}
    # ---------------------------------------------------------------- features
    info, by_player = {}, {}
    for g in RB.GROUPS:
        for e in json.loads((RB.DENSE / g / "index" / "games.json").read_text()):
            _tr, fi, ri = e["game_key"].split("-")
            gk = f"tr:train_{RB.CLASSES[int(fi)]}.csv:{int(ri) - 1}"
            info[gk] = (RB.XFIT / g / f"{e['game_key']}.npz", int(e["hd"]), int(e["label"]), e["player_id"], e["target_color"])
            by_player.setdefault(e["player_id"], []).append(gk)
    with closing(sqlite3.connect(RB.INDEX.as_uri() + "?mode=ro", uri=True)) as con:
        split = dict(con.execute("SELECT player_id, split FROM players"))
    eval_keys = sorted({g for p in pools for c in p["candidates"] for g in c["games"]} |
                       {g for p in pools for q in p["questions"] for g in q["games"]})
    eval_players = {c["player"] for p in pools for c in p["candidates"]}
    tr = sorted(p for p, gs in by_player.items() if split.get(p) == "train" and p not in eval_players and len(set(gs)) >= 20)
    train_players = [tr[int(i)] for i in rng.choice(len(tr), size=min(3000, len(tr)), replace=False)]
    tgames = {p: [sorted(set(by_player[p]))[int(i)] for i in rng.choice(len(set(by_player[p])), size=20, replace=False)]
              for p in train_players}
    need = eval_keys + [g for gs in tgames.values() for g in gs]
    with cf.ThreadPoolExecutor(24) as ex:
        loaded = list(ex.map(lambda k: RB.load_game(info[k][0]), need))
    F = {k: {"lt": RB.cen(a), "nt": b, "lo": RB.cen(c), "no": d, "hd": info[k][1], "col": info[k][4]}
         for k, (a, b, c, d) in zip(need, loaded)}
    log(f"features: eval {len(eval_keys)}, train players {len(train_players)}")

    def r1_post(keys):
        return XE.nb_post(r1, sum(F[k]["lt"] for k in keys)[None, :], len(keys))[0]

    def r1b_post(keys):
        return head_post(Hb, *RB.set_feats(F, keys, Hb["drop_hd1"]), len(keys))

    # ---------------------------------------------------------------- training pairs
    X, Y = [], []
    pc_r1 = {p: r1_post(tgames[p][10:]) for p in train_players}
    pc_rb = {p: r1b_post(tgames[p][10:]) for p in train_players}
    cs = {p: set_stats(F, tgames[p][10:]) for p in train_players}
    for p in train_players:
        for k in XE.SIZES:
            qk = tgames[p][:k]
            qs = set_stats(F, qk)
            negs = [train_players[int(i)] for i in rng.choice(len(train_players), size=11, replace=False)]
            negs = [n for n in negs if n != p][:10]
            cands = [p] + negs
            CR1 = compat(None, r1_post(qk)[None, :], np.stack([pc_r1[c] for c in cands]), r1["pi"])
            CRb = compat(None, r1b_post(qk)[None, :], np.stack([pc_rb[c] for c in cands]), np.array(Hb["pi"]))
            X.append(pair_matrix([qs], [cs[c] for c in cands], CR1, CRb))
            Y += [1] + [0] * len(negs)
    X, Y = np.concatenate(X), np.array(Y)
    model = lgb.train(PARAMS, lgb.Dataset(X, Y), num_boost_round=ROUNDS)
    model.save_model(str(out / "r6_model.txt"))
    log(f"verifier trained on {len(Y)} pairs ({int(Y.sum())} positive), {X.shape[1]} features")

    # ---------------------------------------------------------------- evaluation pools
    P = []
    for pool in pools:
        names = {c["player"]: i for i, c in enumerate(pool["candidates"])}
        Cs = [set_stats(F, c["games"]) for c in pool["candidates"]]
        Qs = [set_stats(F, q["games"]) for q in pool["questions"]]
        pc1 = np.stack([r1_post(c["games"]) for c in pool["candidates"]])
        pq1 = np.stack([r1_post(q["games"]) for q in pool["questions"]])
        pcb = np.stack([r1b_post(c["games"]) for c in pool["candidates"]])
        pqb = np.stack([r1b_post(q["games"]) for q in pool["questions"]])
        CR1 = compat(None, pq1, pc1, r1["pi"])
        CRb = compat(None, pqb, pcb, np.array(Hb["pi"]))
        R6 = model.predict(pair_matrix(Qs, Cs, CR1, CRb), raw_score=True).reshape(len(Qs), len(Cs))
        sz = XE.zrow(XE.style_scores(XE.pool_arrays(pool, emb, XE.P4), len(Cs), len(Qs), "gauss0.5"))
        truth = np.array([names[q["player"]] for q in pool["questions"]])
        R6z = XE.zrow(R6)
        P.append({"design": pool["design"], "truth": truth, "k": np.array([q["k"] for q in pool["questions"]]),
                  "player": np.array([q["player"] for q in pool["questions"]]), "sz": sz, "CR1": CR1, "CRb": CRb, "R6": R6z,
                  "r6_top1": float(np.mean(R6.argmax(1) == truth))})
    log("pools scored")
    d1 = [i for i, r in enumerate(P) if r["design"] == "D1"]
    d2 = [i for i, r in enumerate(P) if r["design"] == "D2"]

    def cv_util(make, grid):
        """LOPO over D1, per query size; D2 uses the parameter chosen on all D1."""
        cache = {(i, g): XE.utility(make(P[i], g), P[i]["truth"])[0] for i in range(len(P)) for g in grid}
        u = {i: np.zeros(len(P[i]["k"])) for i in range(len(P))}
        final = {}
        for s in XE.SIZES:
            for i in d1:
                others = [j for j in d1 if j != i]
                g = max(grid, key=lambda gg: np.mean(np.concatenate([cache[(j, gg)][P[j]["k"] == s] for j in others])))
                m = P[i]["k"] == s
                u[i][m] = cache[(i, g)][m]
            g = max(grid, key=lambda gg: np.mean(np.concatenate([cache[(j, gg)][P[j]["k"] == s] for j in d1])))
            final[s] = g
            for i in d2:
                m = P[i]["k"] == s
                u[i][m] = cache[(i, g)][m]
        return u, final
    Ckey = "CRb" if r1b_adopted else "CR1"
    g1 = [(l1,) for l1 in XE.R1_GRID]
    g12 = [(l1, l2) for l1 in XE.R1_GRID for l2 in L2_GRID]
    g2 = [(l2,) for l2 in L2_GRID]
    U = {}
    U["best"], f_best = cv_util(lambda r, g: r["sz"] + g[0] * r[Ckey], g1)
    U["R1only"], _ = cv_util(lambda r, g: r["sz"] + g[0] * r["CR1"], g1)
    U["best+R6"], f_b6 = cv_util(lambda r, g: r["sz"] + g[0] * r[Ckey] + g[1] * r["R6"], g12)
    U["P4+R6"], f_6 = cv_util(lambda r, g: r["sz"] + g[0] * r["R6"], g2)

    def gain(a, b, idx):
        diff = np.concatenate([U[a][i] - U[b][i] for i in idx])
        grp = np.concatenate([P[i]["player"] for i in idx])
        k = np.concatenate([P[i]["k"] for i in idx])
        g = {"gain": float(diff.mean()), "ci95": XE.cluster_ci(diff, grp, args.boot, rng),
             "level_a": float(np.mean(np.concatenate([U[a][i] for i in idx])))}
        for s in XE.SIZES:
            g[f"k{s}"] = {"gain": float(diff[k == s].mean()), "ci95": XE.cluster_ci(diff[k == s], grp[k == s], args.boot, rng)}
        return g
    res = {"r1b_adopted": r1b_adopted, "current_best": "R1b" if r1b_adopted else "R1",
           "train_pairs": int(len(Y)), "features": int(X.shape[1]),
           "r6_standalone_top1_mean": float(np.mean([r["r6_top1"] for r in P])),
           "levels": {k: {d: float(np.mean(np.concatenate([U[k][i] for i in idx]))) for d, idx in (("D1", d1), ("D2", d2))} for k in U},
           "R6_vs_best": {"D1": gain("best+R6", "best", d1), "D2": gain("best+R6", "best", d2)},
           "rank_only_check": {"P4+R6_vs_P4+R1_D1": gain("P4+R6", "R1only", d1), "P4+R6_vs_P4+R1_D2": gain("P4+R6", "R1only", d2)},
           "lambda_final_best+R6": {str(s): list(v) for s, v in f_b6.items()}, "lambda_final_P4+R6": {str(s): list(v) for s, v in f_6.items()}}
    ok = res["R6_vs_best"]["D1"]["ci95"][0] > 0 and res["R6_vs_best"]["D2"]["gain"] >= 0
    res["adopted"] = bool(ok)
    res["wall_seconds"] = time.time() - t0
    (out / "r6.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    log("R6", json.dumps({"adopted": ok, "levels": res["levels"], "gain": res["R6_vs_best"]["D1"]["gain"],
                          "ci": res["R6_vs_best"]["D1"]["ci95"], "d2": res["R6_vs_best"]["D2"]["gain"]}))


if __name__ == "__main__":
    main()
