#!/usr/bin/env python
"""Final system, end to end: from cached embeddings and rank features to the submission file.

  python src/pipeline/run_final.py --config configs/final_system.json [--workers 12] [--check-against <submitted csv>]

Every number is recomputed here; nothing is read from an earlier scoring run.
  1  harness      per-member score matrices (rule B2) of the 12 development pools (8 x D1, 4 x D2)
  2  fusion       non-negative member weights: leave-one-D1-pool-out for D1 pools, all D1 pools for D2 pools,
                  all 12 pools for the real pools
  3  composite    rowz(style) + l1(k) * C_R1b + l2(k) * rowz(verifier), fixed weights per number of question games k
  4  assignment   soft assignment over the questions of a pool (beta_k from the other harness pools; rho per pool, label-free)
  5  new pools    pub2 / priv2 with the all-12 fusion weights, the same composite and assignment (beta_k from all 12 pools)
  6  old pools    pub / priv: 5-model ensemble, Gaussian rule, one-to-one (Hungarian) first place
  7  submission   rows in the order of the official sample file, CRLF, format checks
Outputs in <out>/: fusion_weights.json, harness_report.json, real_report.json, submission.csv, harness_perq_private.npz.
Only aggregates are printed; per-question arrays stay in the private npz.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402
import r6_eval as R6  # noqa: E402
import soft_assign as SA  # noqa: E402
import style_backend as SB  # noqa: E402
import t1rank  # noqa: E402
import xeval as XE  # noqa: E402
import xeval_r1b as RB  # noqa: E402

KS = (1, 2, 3, 5)
RULE = "B2"
_G = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), "[final]", *a, flush=True)


# ----------------------------------------------------------------------------------------------- auxiliary terms
def load_levers(cfg):
    import lightgbm as lgb
    lev = SB.jload(GP.resolve(cfg["r1_head"]))
    r1 = {"b": np.array(lev["nb_head"]["b"]), "tau": {int(k): v for k, v in lev["nb_head"]["tau"].items()},
          "pi": np.array(lev["nb_head"]["pi"])}
    hb = SB.jload(GP.resolve(cfg["r1b_head"]))
    boosters = [lgb.Booster(model_file=str(GP.resolve(f))) for f in cfg["verifier_models"]]
    lam = {int(k): (float(v[0]), float(v[1])) for k, v in cfg["lambda"].items()}
    return r1, hb, boosters, lam


def harness_features(pools):
    """Per-game rank features of the harness games (cross-fitted fine-tuned HumanSL, rank_features/merge_xfit.py)."""
    info = {}
    for g in RB.GROUPS:
        for e in json.loads((RB.DENSE / g / "index" / "games.json").read_text()):
            _tr, fi, ri = e["game_key"].split("-")
            gk = f"tr:train_{RB.CLASSES[int(fi)]}.csv:{int(ri) - 1}"
            info[gk] = {"xfit": RB.XFIT / g / f"{e['game_key']}.npz", "hd": int(e["hd"]), "col": e["target_color"]}
    keys = sorted({g for p in pools for c in p["candidates"] for g in c["games"]} | {g for p in pools for q in p["questions"] for g in q["games"]})
    with cf.ThreadPoolExecutor(24) as ex:
        xf = list(ex.map(lambda k: RB.load_game(info[k]["xfit"]), keys))
    return {k: {"lt": RB.cen(a), "nt": b, "lo": RB.cen(c), "no": d, "hd": info[k]["hd"], "col": info[k]["col"]} for k, (a, b, c, d) in zip(keys, xf)}


def lever_terms(G, qsets, csets, r1, hb, boosters):
    """C_R1b (rank compatibility with opponent-move evidence) and rowz(verifier) for one pool."""
    nq, nc = len(qsets), len(csets)

    def r1_post(keys):
        return XE.nb_post(r1, sum(G[k]["lt"] for k in keys)[None, :], len(keys))[0]

    def rb_post(keys):
        return R6.head_post(hb, *RB.set_feats(G, keys, hb["drop_hd1"]), len(keys))
    pq1 = np.stack([r1_post(q) for q in qsets]); pc1 = np.stack([r1_post(c) for c in csets])
    pqb = np.stack([rb_post(q) for q in qsets]); pcb = np.stack([rb_post(c) for c in csets])
    CR1 = R6.compat(None, pq1, pc1, r1["pi"])
    CRb = R6.compat(None, pqb, pcb, np.array(hb["pi"]))
    X = R6.pair_matrix([R6.set_stats(G, q) for q in qsets], [R6.set_stats(G, c) for c in csets], CR1, CRb)
    V = XE.zrow(np.mean([b_.predict(X, raw_score=True).reshape(nq, nc) for b_ in boosters], axis=0))
    return CRb, V


def composite(style, CRb, V, ks, lam):
    l1 = np.array([lam[int(x)][0] for x in ks])[:, None]
    l2 = np.array([lam[int(x)][1] for x in ks])[:, None]
    return XE.zrow(style) + l1 * CRb + l2 * V


# ----------------------------------------------------------------------------------------------- workers
def _harness_pool(q):
    G = _G
    pool = G["pools"][q]
    return q, [SB.member_matrix(pool, pool["name"], G["store"], m, RULE, G["oop"]) for m in G["members"]]


def _real_pool(name):
    G = _G
    return name, [SB.member_matrix(G["real"][name], name, G["emb"], m, RULE, G["oop"]) for m in G["members"]]


def _limit_threads():
    from threadpoolctl import threadpool_limits
    _G["_tpl"] = threadpool_limits(1)


def assign(tasks, workers):
    with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"), initializer=_limit_threads) as ex:
        return {name: (final, info) for name, final, _grid, info in ex.map(SA.assign_pool, tasks)}


# ----------------------------------------------------------------------------------------------- old pools
def old_pool_rows(tests, emb_dir, members):
    """Original pools (400 questions x 400 candidates, 100 games each): Gaussian rule per member, mean over the members,
    one-to-one (Hungarian) first place, score order for places 2-5."""
    rows = {}
    for pref, tag in (("pub", "public"), ("priv", "private")):
        z = np.load(emb_dir / f"embeddings_{pref}.npz", allow_pickle=True)
        if not z["valid"].all():
            raise SystemExit(f"{pref}: invalid games in the old-pool embeddings")
        eidx = {k: i for i, k in enumerate(z["keys"].tolist())}
        with (tests / f"player_identification_candidates_{tag}.csv").open(newline="", encoding="utf-8-sig") as fh:
            cands = [(r["game_id"], r["player_id"]) for r in csv.DictReader(fh)]
        with (tests / f"player_identification_test_{tag}.csv").open(newline="", encoding="utf-8-sig") as fh:
            ques = [(r["question_id"], int(r["num_games"])) for r in csv.DictReader(fh)]
        names = sorted({p for _g, p in cands})
        ni = {p: i for i, p in enumerate(names)}
        c_rows = np.array([eidx["c:" + g] for g, _p in cands])
        c_owner = np.array([ni[p] for _g, p in cands])
        q_rows = np.array([eidx[f"q:{q}:{i}"] for q, k in ques for i in range(k)])
        q_owner = np.array([qi for qi, (_q, k) in enumerate(ques) for _ in range(k)])
        total = None
        for model, kind in members:
            vec = z[f"{model}_{kind}"].astype(np.float64)
            fit = t1rank.SupportFit(vec[c_rows], c_owner, len(names), need_whiten=True)
            sc = t1rank.query_scores(fit, vec[q_rows], q_owner, len(ques), aggregation="mean", rule="gaussian")
            total = sc if total is None else total + sc
        top = t1rank.hungarian_topk(total / len(members), 5)
        for qi, (q, _k) in enumerate(ques):
            rows[q] = [names[j] for j in top[qi]]
        log(f"old pool {pref}: {len(ques)} questions, {len(names)} candidates")
    return rows


# ----------------------------------------------------------------------------------------------- submission
def check_submission(text, sample_lines, tests):
    pools = {}
    for pref, fname in (("pub", "player_identification_candidates_public.csv"), ("priv", "player_identification_candidates_private.csv"),
                        ("pub2", "player_identification_candidates2_public.csv"), ("priv2", "player_identification_candidates2_private.csv")):
        with (tests / fname).open(newline="", encoding="utf-8-sig") as fh:
            pools[pref] = {r["player_id"] for r in csv.DictReader(fh)}
    lines = text.split("\r\n")
    rows = [ln.split(",") for ln in lines[1:-1]]
    return {"header_equals_sample": lines[0] == sample_lines[0], "ends_with_crlf": lines[-1] == "", "no_bare_lf": "\n" not in text.replace("\r\n", ""),
            "ascii": text.isascii(), "rows_1600": len(rows) == 1600, "order_equals_sample": [r[0] for r in rows] == [x.split(",")[0] for x in sample_lines[1:]],
            "five_distinct_candidates": all(len(r) == 6 and len(set(r[1:])) == 5 for r in rows),
            "candidates_belong_to_pool": all(c in pools[r[0].split("_q_")[0]] for r in rows for c in r[1:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--check-against", type=Path, default=None, help="a submission file to compare with, byte for byte")
    a = ap.parse_args()
    cfg = SB.jload(a.config)
    out = GP.resolve(cfg["out"])
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    out.mkdir(parents=True)
    tests = GP.resolve(cfg["tests_dir"])
    members = [(m["member"], m["kind"]) for m in SB.jload(GP.REPO / cfg["members"])["members"]]
    r1, hb, boosters, lam = load_levers(cfg["levers"])
    rep = {"members": len(members), "rule": RULE, "lambda": {str(k): list(v) for k, v in lam.items()}}
    # ------------------------------------------------------------------------------------------- 1 harness matrices
    pools = SB.jload(GP.resolve(cfg["harness"]["pools"]))["pools"]
    n = len(pools)
    names, designs = [p["name"] for p in pools], [p["design"] for p in pools]
    K = [np.array([q["k"] for q in p["questions"]]) for p in pools]
    cidx = [{c["player"]: i for i, c in enumerate(p["candidates"])} for p in pools]
    truth = [np.array([cidx[j][q["player"]] for q in p["questions"]]) for j, p in enumerate(pools)]
    player = [np.array([q["player"] for q in p["questions"]]) for p in pools]
    emb_files = []
    for f in cfg["harness"]["embeddings"]:          # files or glob patterns; later files override earlier ones per array
        q_ = GP.resolve(f)
        emb_files += sorted(str(x) for x in q_.parent.glob(q_.name)) if "*" in q_.name else [str(q_)]
    store = SB.Store(emb_files)
    missing = [f"{m}_{k}" for m, k in members if f"{m}_{k}" not in store.arr]
    if missing:
        raise SystemExit(f"harness embeddings lack {missing[:5]} ...")
    oop = SB.OOP(pools, store)
    _G.update(pools=pools, store=store, members=members, oop=oop)
    per_pool = {}
    with cf.ProcessPoolExecutor(min(a.workers, n), mp_context=mp.get_context("fork")) as ex:
        for q, mats in ex.map(_harness_pool, range(n)):
            per_pool[names[q]] = mats
            log(f"harness member matrices of {names[q]} ready")
    # ------------------------------------------------------------------------------------------- 2 fusion
    truths_by = dict(zip(names, truth))
    fused, frec = SB.fused_harness(per_pool, pools, truths_by, "f1")
    w_all = np.asarray(frec["all12"], np.float64)
    SB.jdump(out / "fusion_weights.json", {"members": [list(m) for m in members], "rule": RULE, **frec})
    rep["fusion_all12"] = {"nonzero": int((w_all > 1e-9).sum()), "sum": float(w_all.sum()),
                           "weights": {members[i][0]: float(w_all[i]) for i in np.argsort(-w_all) if w_all[i] > 1e-9}}
    log("fusion (all 12 pools): non-zero members", rep["fusion_all12"]["nonzero"])
    del per_pool
    # ------------------------------------------------------------------------------------------- 3 composite, 4 assignment (harness)
    G = harness_features(pools)
    S = []
    for j, p in enumerate(pools):
        CRb, V = lever_terms(G, [q["games"] for q in p["questions"]], [c["games"] for c in p["candidates"]], r1, hb, boosters)
        S.append(composite(fused[names[j]], CRb, V, K[j], lam))
    del G
    Q, C = S[0].shape
    prior = {r: SA.prior_K(Q, C, r) for r in (1.0,) + SA.RHO_GRID}
    betas = [SA.fit_beta([S[q] for q in range(n) if q != t], [truth[q] for q in range(n) if q != t], [K[q] for q in range(n) if q != t])
             for t in range(n)]
    beta_all = SA.fit_beta(S, truth, K)
    res = assign([(names[t], S[t], K[t], betas[t], SA.SEED + t, prior) for t in range(n)], a.workers)
    u = {"style": np.concatenate([XE.utility(fused[names[t]], truth[t])[0] for t in range(n)]),
         "composite": np.concatenate([XE.utility(S[t], truth[t])[0] for t in range(n)]),
         "assigned": np.concatenate([XE.utility(res[names[t]][0], truth[t])[0] for t in range(n)])}
    design_all = np.concatenate([[designs[t]] * len(K[t]) for t in range(n)])
    k_all, player_all = np.concatenate(K), np.concatenate(player)
    np.savez(out / "harness_perq_private.npz", k=k_all, design=design_all, player=player_all, **u)
    hr = {"levels": {kind: {d: {"all": float(v[design_all == d].mean()), **{f"k{s}": float(v[(design_all == d) & (k_all == s)].mean()) for s in KS}}
                            for d in ("D1", "D2")} for kind, v in u.items()},
          "beta_all": beta_all, "rho_hat": {d: [res[names[t]][1]["rho_hat"] for t in range(n) if designs[t] == d] for d in ("D1", "D2")}}
    SB.jdump(out / "harness_report.json", hr)
    log("harness levels", json.dumps({kind: {d: round(v[d]["all"], 4) for d in v} for kind, v in hr["levels"].items()}))
    # ------------------------------------------------------------------------------------------- 5 real new pools
    real = SB.jload(GP.resolve(cfg["real"]["sets"]))
    _G.update(real=real, emb=SB.EmbDir(GP.resolve(cfg["real"]["embeddings_dir"])))
    Gr = SB.real_features(GP.resolve(cfg["real"]["rank_target"]), GP.resolve(cfg["real"]["rank_opp_dir"]), tests)
    with cf.ProcessPoolExecutor(len(real), mp_context=mp.get_context("fork")) as ex:
        real_mats = dict(ex.map(_real_pool, list(real)))
    tasks, meta = [], {}
    for i, (pname, rp) in enumerate(real.items()):
        ks = np.array([q["k"] for q in rp["questions"]])
        style = SB.combine(real_mats[pname], w_all)
        CRb, V = lever_terms(Gr, [q["games"] for q in rp["questions"]], [c["games"] for c in rp["candidates"]], r1, hb, boosters)
        Sr = composite(style, CRb, V, ks, lam)
        tasks.append((pname, Sr, ks, beta_all, SA.SEED + 100 + i, prior))
        meta[pname] = (Sr, [q["qid"] for q in rp["questions"]], [c["player"] for c in rp["candidates"]])
    rres = assign(tasks, a.workers)
    rows, rr = {}, {}
    for pname, (Sr, qids, cands) in meta.items():
        final, info = rres[pname]
        top0 = np.argsort(-Sr, axis=1, kind="stable")[:, :5]
        top1 = np.argsort(-final, axis=1, kind="stable")[:, :5]
        for qi, q in enumerate(qids):
            rows[q] = [cands[j] for j in top1[qi]]
        rr[pname] = {"rho_hat": info["rho_hat"], "E_post_K_at_rho_hat": info["E_post_K_at_rho_hat"],
                     "top1_changed_by_assignment": int((top0[:, 0] != top1[:, 0]).sum()),
                     "distinct_top1": [int(len(set(top0[:, 0].tolist()))), int(len(set(top1[:, 0].tolist())))]}
    SB.jdump(out / "real_report.json", rr)
    log("real pools", json.dumps(rr))
    # ------------------------------------------------------------------------------------------- 6 old pools, 7 submission
    rows.update(old_pool_rows(tests, GP.resolve(cfg["old_pools"]["embeddings_dir"]), [tuple(m) for m in cfg["old_pools"]["members"]]))
    sample = [x for x in (tests / cfg.get("sample", "sample_submission_player_v2.csv")).read_bytes().decode("utf-8").split("\r\n") if x]
    order = [x.split(",")[0] for x in sample[1:]]
    text = "\r\n".join([sample[0]] + [",".join([q] + rows[q]) for q in order]) + "\r\n"
    path = out / "submission.csv"
    path.write_bytes(text.encode("utf-8"))
    checks = check_submission(text, sample, tests)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {"submission": str(path), "sha256": digest, "checks": checks, "all_checks_pass": all(checks.values())}
    if a.check_against:
        ref = a.check_against.read_bytes()
        ref_rows = {ln.split(",")[0]: ln for ln in ref.decode("utf-8").split("\r\n")[1:] if ln}
        mine = {ln.split(",")[0]: ln for ln in text.split("\r\n")[1:] if ln}
        diff = {pref: int(sum(mine[q] != ref_rows.get(q) for q in order if q.split("_q_")[0] == pref)) for pref in ("pub", "priv", "pub2", "priv2")}
        result["check_against"] = {"file": str(a.check_against), "sha256": hashlib.sha256(ref).hexdigest(), "identical": ref == path.read_bytes(),
                                   "rows_differing_by_pool": diff}
    SB.jdump(out / "result.json", dict(rep, **result))
    log("RESULT", json.dumps(result))
    return 0 if result["all_checks_pass"] and (not a.check_against or result["check_against"]["identical"]) else 1


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID") and not os.environ.get("GO_ALLOW_LOCAL"):
        print("note: this step needs about 30 CPU-core minutes x 12 cores and 40 GB of memory; set GO_ALLOW_LOCAL=1 to run outside a scheduler")
        sys.exit(2)
    sys.exit(main())
