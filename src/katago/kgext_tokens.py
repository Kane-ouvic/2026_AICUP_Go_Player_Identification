#!/usr/bin/env python3
"""kgext: HumanSL tokens of the external subset, through the unchanged kgstyle extractor (PLAN.md section 2).

  python kgext_tokens.py --rank R --world W --out <X>/tokens [--manifest <X>/tokens/subset] [--limit N]
                         [--workers 11] [--resume-partial] [--salvage-strict]

``kg_tokens.py`` in this directory is a byte-identical copy of the kgstyle extractor. This wrapper only replaces
its job list (group ``ext``: the manifest's moves as a minimal SGF, hd = consolidated ``ha``) and its gate
(G-ext, PLAN.md), then calls ``kg_tokens.main`` — so featurize / Net / Writer / process / salvage are the train
group's code. Output <out>/ext/r<rank>/ readable by ``kgdata.TokenGroup(<out>, "ext")``.
Rank 0 writes <out>/gate.json; other ranks wait for a passing gate (exit 3 on failure, 7 on a 40-min timeout).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import kg_tokens as KT  # noqa: E402  (the identical copy in this directory)
from kgext_subset import EXT, moves_to_sgf  # noqa: E402

GROUP = "ext"
KG_TOKENS_SHA = "1897a639824e020691c434f18a1043b9cfdabc7a417faa32efc38aa5c131ffa6"  # sha256 of kg_tokens.py in this repository
CFG = {"manifest": None, "limit": 0}


class Manifest:
    def __init__(self, d):
        d = Path(d)
        z = np.load(d / "entries.npz")
        self.key = [str(k) for k in z["key"].tolist()]
        self.entry = z["entry"]
        self.player = z["player"]
        self.target_black = z["target_black"]
        self.ha = z["ha"]
        self.own_tokens = z["own_tokens"]
        self.mv_off = z["mv_off"]
        self.moves = np.memmap(d / "moves.bin", dtype=np.uint8, mode="r") if self.mv_off[-1] else np.zeros(0, np.uint8)
        self.subset = json.loads((d / "subset.json").read_text())

    def __len__(self):
        return len(self.key)

    def mv(self, i):
        return bytes(self.moves[self.mv_off[i]:self.mv_off[i + 1]]).decode("ascii")

    def job(self, i):
        return (self.key[i], moves_to_sgf(self.mv(i)), "B" if self.target_black[i] else "W", int(self.ha[i]))


def ext_jobs_for(group, rank, world, rows=None):
    if group != GROUP:
        raise ValueError(f"kgext extracts only the '{GROUP}' group, not {group!r}")
    man = CFG["manifest"]
    lo, hi = KT.block(len(man), rank, world)
    if CFG["limit"]:
        hi = min(hi, lo + CFG["limit"])
    return [man.job(i) for i in range(lo, hi)], len(man)


class _Arrays:
    """Interval arrays of the external store (what go_stage2.data.store_game needs)."""

    def __init__(self):
        d = EXT / "train"
        for k in ("point", "black", "start", "end", "stone_offsets", "target_black"):
            setattr(self, k, np.load(d / f"{k}.npy", mmap_mode="r"))


def ext_gate(pool, net, rows, out: Path, rank_dev):
    import torch
    from go_stage2.data import game_moves, store_game
    H = KT.H
    man = CFG["manifest"]
    rng = np.random.default_rng(20261114)
    res = {"profile": KT.PROFILE, "checkpoint_sha256": H.CKPT_SHA256, "load_mode": net.mode,
           "kg_tokens_sha256": hashlib.sha256((CODE / "kg_tokens.py").read_bytes()).hexdigest()}
    # (c) subset verification + key disjointness
    harness = set(json.loads((KT.XEVAL / "handles.json").read_text()))
    comp = set(json.loads((KT.STORE / "train" / "games.json").read_text())["handles"])
    keys = set(man.key)
    res["subset"] = {k: man.subset[k] for k in ("players", "entries", "verify_pass", "verify_mismatches", "predicted_tokens")}
    res["key_overlap_harness"] = len(keys & harness)
    res["key_overlap_comp_train"] = len(keys & comp)
    res["duplicate_keys"] = len(man) - len(keys)
    # samples drawn from the whole manifest (independent of rank blocks / --limit)
    pol_idx = rng.choice(len(man), 64, replace=False)
    al_idx = np.sort(rng.choice(len(man), 300, replace=False))
    idx = list(pol_idx) + [i for i in al_idx if i not in set(pol_idx)]
    jobs = [man.job(int(i)) for i in idx]
    kept, _ = KT.process(jobs, pool, net, writer=None, keep=True, label="gate")
    st = _Arrays()
    ok, bad, len_ok = 0, [], 0
    for i in al_idx:
        arr, info = kept[man.key[int(i)]]
        t, p = game_moves(*store_game(st, int(man.entry[int(i)]))[:3], bool(st.target_black[int(man.entry[int(i)])]))
        t, p = t[:KT.MAX_TOK], p[:KT.MAX_TOK]
        if arr is not None and np.array_equal(arr[3][:, 0].astype(np.int64), t) and np.array_equal(arr[3][:, 1].astype(np.int64), p) \
                and np.array_equal(arr[3][:, 2].astype(np.int64), t):  # no passes: KataGo index = time
            ok += 1
        elif len(bad) < 5:
            bad.append({"n_mine": 0 if arr is None else int(len(arr[3])), "n_store": int(len(t)), "status": info["status"]})
        len_ok += int(arr is not None and len(arr[3]) == int(man.own_tokens[int(i)]))
    res["alignment"] = {"games": len(al_idx), "identical": ok, "frac": ok / len(al_idx), "examples": bad,
                        "n_equals_predicted": len_ok}
    # (a) policy vs the hslft reference featurisation
    diffs, legal_mis, n_games, n_pos, ref_fail = [], 0, 0, 0, 0
    pj = jobs[:64]
    refs = pool.map(KT._ref_featurize, [(k, s, hd) for k, s, _c, hd in pj], chunksize=1)
    for (key, _s, _c, _hd), feats in zip(pj, refs):
        arr, _info = kept[key]
        if arr is None or feats is None:
            ref_fail += 1
            continue
        kgidx = arr[3][:, 2].astype(np.int64)
        xb = H.unpack_bits_torch(torch.from_numpy(feats["bin"][kgidx]).to(rank_dev))
        gb = torch.from_numpy(feats["glob"][kgidx]).to(rank_dev)
        mv = torch.from_numpy(feats["move"][kgidx]).to(rank_dev)
        with torch.no_grad():
            legal = H.legal_mask_torch(xb)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = H.policy_forward(net.model, xb, gb, net.meta.expand(xb.shape[0], -1))[:, H.POLICY_MAIN]
            lp = H.masked_log_softmax(logits, legal).gather(1, mv.view(-1, 1)).squeeze(1).float().cpu().numpy()
        diffs.append(np.abs(arr[2][:, 0].astype(np.float64) - lp))
        nl = legal[:, :361].sum(1).float().cpu().numpy() / 361.0
        legal_mis += int(np.sum(np.abs(nl - arr[2][:, 7]) > 1e-6))
        n_games += 1
        n_pos += len(lp)
    d = np.concatenate(diffs) if diffs else np.array([np.inf])
    res["policy"] = {"games": n_games, "positions": n_pos, "ref_or_mine_failed": ref_fail, "max_abs_diff": float(d.max()),
                     "mean_abs_diff": float(d.mean()), "p99_abs_diff": float(np.quantile(d, 0.99)), "legal_count_mismatch": legal_mis}
    res["komi_ha_counts_in_sample"] = {str(v): int(sum(j[3] == v for j in jobs)) for v in (0, 1)}
    res["checks"] = {"policy_max": res["policy"]["max_abs_diff"] <= 0.01, "policy_mean": res["policy"]["mean_abs_diff"] <= 0.001,
                     "legal_counts": legal_mis == 0, "policy_games": n_games >= 60, "alignment": res["alignment"]["frac"] >= 0.99,
                     "subset_verified": bool(man.subset.get("verify_pass")), "keys_disjoint": res["key_overlap_harness"] == 0
                     and res["key_overlap_comp_train"] == 0 and res["duplicate_keys"] == 0,
                     "kg_tokens_identical_copy": res["kg_tokens_sha256"] == KG_TOKENS_SHA}
    res["pass"] = all(res["checks"].values())
    (out / "gate.json").write_text(json.dumps(res, indent=1) + "\n")
    KT.log("GATE-EXT", json.dumps(res["checks"]), "PASS" if res["pass"] else "FAIL")
    if not res["pass"]:
        sys.exit(3)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=None, help="default <out>/subset")
    ap.add_argument("--limit", type=int, default=0, help="extract only the first N jobs of this rank's block (smoke)")
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-gate", action="store_true")
    mine, rest = ap.parse_known_args()
    if "--groups" in rest:
        raise SystemExit("--groups is fixed to 'ext'")
    CFG["manifest"] = Manifest(mine.manifest or mine.out / "subset")
    CFG["limit"] = mine.limit
    KT.jobs_for = ext_jobs_for
    KT.gate = ext_gate
    gate_path = mine.out / "gate.json"
    if mine.rank != 0 and not mine.no_gate:
        t0 = time.time()
        while not gate_path.exists():
            if time.time() - t0 > 2400:
                KT.log("timeout waiting for the rank-0 gate")
                sys.exit(7)
            time.sleep(10)
    if gate_path.exists() and not mine.no_gate and not json.loads(gate_path.read_text())["pass"]:
        KT.log("gate failed: not extracting")
        sys.exit(3)
    sys.argv = [sys.argv[0], "--rank", str(mine.rank), "--out", str(mine.out), "--groups", GROUP] + \
        (["--no-gate"] if mine.no_gate else []) + rest
    KT.main()


if __name__ == "__main__":
    main()
