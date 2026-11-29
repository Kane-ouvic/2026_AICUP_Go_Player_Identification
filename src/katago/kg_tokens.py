#!/usr/bin/env python3
"""kgstyle Stage 1: frozen HumanSL (b18c384nbt-humanv0, original weights) move tokens. One process per GPU.

  python kg_tokens.py --rank R --world W --out <W>/tokens [--groups real,harness,train] [--workers 11]

Per target-colour non-pass move (first 256): trunk-final vector at the played point (384), its board mean
(384), 8 policy/value scalars, (time, store point, KataGo move index). Profile rank_1d, policy channel 0,
fp16 autocast, symmetry 0. Output <out>/<group>/r<rank>/{pt,pool,sc,meta}.bin + games.json + done.json.
Rank 0 runs the correctness gate (PLAN.md G-tok) first and writes <out>/gate.json; every rank waits for a
passing gate before the 'train' group.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402
import kgfeat as K  # noqa: E402
import hsl_model as H  # noqa: E402

from go_rank_v2.encode import encode_sgf  # noqa: E402

csv.field_size_limit(1 << 30)
TRAIN_CSV = GP.path("train_csv")
STORE = GP.path("store")
XEVAL = GP.path("harness_xeval")
TESTS = GP.path("tests_new")
PROFILE = "1d"
MAX_TOK = 256
DIM = 384
NSC = 8
HD_RE = re.compile(r"HD\[(\d+)\]")
SC_NAMES = ["logp_played", "log1p_rank_played", "entropy", "logp_top1", "logp_pass", "value_win_minus_loss",
            "score_mean_raw", "legal_frac"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def hd_of(sgf):
    h = HD_RE.search(sgf.split(";")[1] if ";" in sgf else sgf)
    return int(h.group(1)) if h else 0


# --------------------------------------------------------------------------- job lists
class CsvRows:
    """Lazy per-file reader of the training CSVs: (file, ordinal) -> (sgf, color, player)."""

    def __init__(self):
        self.cache = {}

    def get_many(self, handles):
        by_file = {}
        for h in handles:
            f, o = h.rsplit(":", 1)
            by_file.setdefault(f, set()).add(int(o))
        out = {}
        for f, ords in by_file.items():
            with open(TRAIN_CSV / f, newline="", encoding="utf-8-sig") as fh:
                for o, row in enumerate(csv.DictReader(fh), 1):
                    if o in ords:
                        out[f"{f}:{o}"] = (row["sgf_content"], row["color"].strip().upper(), row["player_id"])
        missing = [h for h in handles if h not in out]
        if missing:
            raise RuntimeError(f"{len(missing)} handles missing from CSVs, e.g. {missing[:3]}")
        return out


def real_jobs():
    jobs = []
    for pool, tag in (("pub2", "public"), ("priv2", "private")):
        with open(TESTS / f"player_identification_candidates2_{tag}.csv", newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                jobs.append((f"{pool}|c:{r['game_id']}", r["sgf_content"], r["color"].strip().upper()))
        with open(TESTS / f"player_identification_test2_{tag}.csv", newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                for i in range(int(r["num_games"])):
                    jobs.append((f"{pool}|q:{r['question_id']}:{i}", r[f"sgf_{i + 1}"], r[f"color_{i + 1}"].strip().upper()))
    return jobs


def block(n, rank, world):
    return n * rank // world, n * (rank + 1) // world


def group_keys(group):
    if group == "real":
        return None  # built from the CSVs
    if group == "harness":
        return json.loads((XEVAL / "handles.json").read_text())
    if group == "train":
        return json.loads((STORE / "train" / "games.json").read_text())["handles"]
    raise ValueError(group)


def jobs_for(group, rank, world, rows: CsvRows):
    if group == "real":
        allj = real_jobs()
        lo, hi = block(len(allj), rank, world)
        return [(k, s, c, hd_of(s)) for k, s, c in allj[lo:hi]], len(allj)
    keys = group_keys(group)
    lo, hi = block(len(keys), rank, world)
    mine = keys[lo:hi]
    got = rows.get_many(mine)
    if group == "train":
        tb = np.load(STORE / "train" / "target_black.npy", mmap_mode="r")[lo:hi]
        for h, b in zip(mine, tb):
            if got[h][1] != ("B" if b else "W"):
                raise RuntimeError(f"colour mismatch store vs CSV at {h}")
    return [(h, got[h][0], got[h][1], hd_of(got[h][0])) for h in mine], len(keys)


# --------------------------------------------------------------------------- CPU worker
def _first_refused(moves, movers):
    from board import Board
    b = Board(19)
    for i, (m, blk) in enumerate(zip(moves, movers)):
        try:
            b.play(Board.BLACK if blk else Board.WHITE, K.pos_to_loc(K.store_to_pos(int(m))))
        except Exception:  # noqa: BLE001
            return i
    return len(moves)


def featurize(job):
    """job = (key, sgf, color, hd) -> (key, feats | None, info)."""
    key, sgf, color, hd = job
    info = {"hd": int(hd), "color": color, "status": "ok", "truncated_at": -1, "setup": 0}
    try:
        rec = encode_sgf(sgf)
    except Exception as exc:  # noqa: BLE001
        info["status"] = f"parse:{type(exc).__name__}"
        return key, None, info
    moves = np.asarray(rec.moves, np.int64)
    movers = np.asarray(rec.movers, bool)
    info["setup"] = int(np.sum(np.asarray(rec.stone_start) == 0))
    info["n_moves"] = int(len(moves))
    komi = 6.5 if hd == 0 else 0.5
    tb = color == "B"
    for attempt in range(2):
        nonpass = moves != K.PASS
        times = np.concatenate([[0], np.cumsum(nonpass)[:-1]]) if len(moves) else np.zeros(0, np.int64)
        pos = np.nonzero((movers == tb) & nonpass)[0][:MAX_TOK]
        if len(pos) == 0:
            info["status"] = "no_tokens"
            return key, None, info
        try:
            binp, glob, mv, pb = K.GameReplay(moves, movers, komi).inputs(pos)
            break
        except Exception:  # noqa: BLE001 - KataGo board refused a move: truncate before it, once
            if attempt:
                info["status"] = "replay_error"
                return key, None, info
            cut = _first_refused(moves, movers)
            info["truncated_at"] = int(cut)
            moves, movers = moves[:cut], movers[:cut]
    meta = np.stack([times[pos], moves[pos], pos], axis=1).astype(np.int16)
    return key, {"bin": K.pack_bin(binp), "glob": glob, "kgpos": mv.astype(np.int64), "meta": meta}, info


def count_job(job):
    """Token (time, point, kg index) rows of featurize() without the KataGo feature replay (salvage check)."""
    key, sgf, color, hd = job
    info = {"hd": int(hd), "color": color, "status": "ok", "truncated_at": -1, "setup": 0}
    try:
        rec = encode_sgf(sgf)
    except Exception as exc:  # noqa: BLE001
        info["status"] = f"parse:{type(exc).__name__}"
        return key, None, info
    moves = np.asarray(rec.moves, np.int64)
    movers = np.asarray(rec.movers, bool)
    info["setup"] = int(np.sum(np.asarray(rec.stone_start) == 0))
    info["n_moves"] = int(len(moves))
    tb = color == "B"
    for attempt in range(2):
        nonpass = moves != K.PASS
        times = np.concatenate([[0], np.cumsum(nonpass)[:-1]]) if len(moves) else np.zeros(0, np.int64)
        pos = np.nonzero((movers == tb) & nonpass)[0][:MAX_TOK]
        if len(pos) == 0:
            info["status"] = "no_tokens"
            return key, None, info
        last = int(pos[-1])
        cut = _first_refused(moves[:last + 1], movers[:last + 1])
        if cut > last:
            break
        if attempt:
            info["status"] = "replay_error"
            return key, None, info
        info["truncated_at"] = int(cut)
        moves, movers = moves[:cut], movers[:cut]
    return key, np.stack([times[pos], moves[pos], pos], axis=1).astype(np.int16), info


# --------------------------------------------------------------------------- GPU
class Net:
    def __init__(self, dev, batch, verify):
        import torch
        self.torch = torch
        state, mode = H.read_checkpoint(verify=verify)
        model = H.build_model(state, "model")
        del state
        self.model = model.to(dev).eval()
        self.mode = mode
        self.dev = dev
        self.batch = batch
        self.meta = torch.from_numpy(H.meta_table([PROFILE])).to(dev)  # (1,192)
        self.fallbacks = 0

    def forward_all(self, xs, xg, xm):
        m = self.model
        mask = xs[:, 0:1, :, :].contiguous()
        mask_sum_hw = self.torch.sum(mask, dim=(2, 3), keepdim=True)
        mask_sum = self.torch.sum(mask)
        out = m.conv_spatial(xs) + m.linear_global(xg).unsqueeze(-1).unsqueeze(-1)
        out = out + m.metadata_encoder.forward(xm, None).unsqueeze(-1).unsqueeze(-1)
        for blk in m.blocks:
            out = blk(out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None)
        out = m.norm_trunkfinal(out, mask=mask, mask_sum=mask_sum)
        out = m.act_trunkfinal(out)
        pol = m.policy_head(out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None)
        vh = m.value_head
        v1 = vh.act1(vh.bias1(vh.conv1(out), mask=mask, mask_sum=mask_sum))
        pooled = vh.gpool(v1, mask=mask, mask_sum_hw=mask_sum_hw).squeeze(-1).squeeze(-1)
        v2 = vh.act2(vh.linear2(pooled))
        return out, pol, vh.linear_valuehead(v2), vh.linear_miscvaluehead(v2)

    def run(self, xb_all, gb_all, mv_all):
        """packed bins (n,22,46), globals (n,19), KataGo pos (n,) -> pt, pool (n,384) fp16; sc (n,8) fp32."""
        torch = self.torch
        n = len(mv_all)
        pt_o = np.zeros((n, DIM), np.float16)
        pool_o = np.zeros((n, DIM), np.float16)
        sc_o = np.zeros((n, NSC), np.float32)
        B = self.batch
        with torch.no_grad():
            for s in range(0, n, B):
                nr = min(B, n - s)
                pad = B - nr
                xb_np, gb_np, mv_np = xb_all[s:s + nr], gb_all[s:s + nr], mv_all[s:s + nr]
                if pad:
                    xb_np = np.concatenate([xb_np, np.zeros((pad,) + xb_np.shape[1:], xb_np.dtype)])
                    gb_np = np.concatenate([gb_np, np.zeros((pad,) + gb_np.shape[1:], gb_np.dtype)])
                    mv_np = np.concatenate([mv_np, np.full(pad, 0, mv_np.dtype)])
                xb = H.unpack_bits_torch(torch.from_numpy(xb_np).to(self.dev))
                xb[nr:, 0] = 1.0
                gb = torch.from_numpy(gb_np).to(self.dev)
                mv = torch.from_numpy(mv_np).to(self.dev)
                legal = H.legal_mask_torch(xb)
                xm = self.meta.expand(B, -1)
                for prec in (torch.float16, torch.bfloat16):
                    with torch.autocast("cuda", dtype=prec):
                        trunk, pol, val, misc = self.forward_all(xb, gb, xm)
                    logits = pol[:, H.POLICY_MAIN].float()
                    lsm = H.masked_log_softmax(logits, legal)
                    lp = lsm.gather(1, mv.view(-1, 1)).squeeze(1)
                    if bool(torch.isfinite(logits[:nr]).all()) and bool(torch.isfinite(trunk[:nr]).all()):
                        break
                    self.fallbacks += 1
                flat = trunk.flatten(2)  # (B, 384, 361)
                at = flat.gather(2, mv.view(-1, 1, 1).expand(-1, flat.shape[1], 1)).squeeze(2)
                pooled = flat.float().mean(2)
                lm = logits.masked_fill(~legal, float("-inf"))
                played = lm.gather(1, mv.view(-1, 1))
                rank = (lm > played).sum(1).float()
                p = lsm.exp()
                ent = -torch.where(legal, p * lsm, torch.zeros_like(p)).sum(1)
                v = torch.softmax(val.float(), 1)
                sc = torch.stack([lp.clamp(min=-30.0), torch.log1p(rank), ent, lsm.max(1).values, lsm[:, 361],
                                  v[:, 0] - v[:, 1], misc[:, 0].float(), legal[:, :361].sum(1).float() / 361.0], 1)
                pt_o[s:s + nr] = at[:nr].half().cpu().numpy()
                pool_o[s:s + nr] = pooled[:nr].half().cpu().numpy()
                sc_o[s:s + nr] = sc[:nr].cpu().numpy()
        return pt_o, pool_o, sc_o


# --------------------------------------------------------------------------- shard writer
class Writer:
    NAMES = ("pt", "pool", "sc", "meta")

    def __init__(self, d: Path, resume=None):
        self.d = d
        if resume is not None:  # (games, n): salvaged prefix, files already truncated to n tokens
            self.games, self.n = list(resume[0]), int(resume[1])
            self.f = {k: open(d / f"{k}.bin", "ab") for k in self.NAMES}
            return
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        self.f = {k: open(d / f"{k}.bin", "wb") for k in self.NAMES}
        self.n = 0
        self.games = []

    def add(self, key, info, arrays=None):
        if arrays is None:
            self.games.append(dict(info, key=key, start=self.n, n=0))
            return
        pt, pool, sc, meta = arrays
        m = len(pt)
        self.f["pt"].write(np.ascontiguousarray(pt, np.float16).tobytes())
        self.f["pool"].write(np.ascontiguousarray(pool, np.float16).tobytes())
        self.f["sc"].write(np.ascontiguousarray(np.clip(sc, -6e4, 6e4), np.float16).tobytes())
        self.f["meta"].write(np.ascontiguousarray(meta, np.int16).tobytes())
        self.games.append(dict(info, key=key, start=self.n, n=m))
        self.n += m

    def close(self, extra):
        for f in self.f.values():
            f.close()
        (self.d / "games.json").write_text(json.dumps(self.games) + "\n")
        done = {"tokens": self.n, "games": len(self.games),
                "shapes": {"pt": [self.n, DIM], "pool": [self.n, DIM], "sc": [self.n, NSC], "meta": [self.n, 3]},
                "dtypes": {"pt": "float16", "pool": "float16", "sc": "float16", "meta": "int16"},
                "sc_names": SC_NAMES, "meta_names": ["time", "store_point", "kg_index"], **extra}
        (self.d / "done.json").write_text(json.dumps(done, indent=1) + "\n")


def process(jobs, pool, net, writer=None, keep=False, label="", flush_at=6144):
    """Featurize (pool) + GPU; write to ``writer`` or return {key: (arrays, info, lp32)} when keep."""
    kept = {}
    pend, bins, globs, mvs = [], [], [], []
    stats = {"games": 0, "tokens": 0, "status": {}, "truncated": 0, "setup_games": 0}
    t0 = time.time()

    def flush():
        nonlocal pend, bins, globs, mvs
        if not pend:
            return
        pt, pl, sc = net.run(np.concatenate(bins), np.concatenate(globs), np.concatenate(mvs))
        off = 0
        for key, feats, info in pend:
            m = len(feats["kgpos"])
            arr = (pt[off:off + m], pl[off:off + m], sc[off:off + m], feats["meta"])
            if keep:
                kept[key] = (arr, info)
            if writer is not None:
                writer.add(key, info, arr)
            off += m
        pend, bins, globs, mvs = [], [], [], []

    ntok_pending = 0
    for key, feats, info in pool.imap(featurize, jobs, chunksize=2):
        stats["games"] += 1
        stats["status"][info["status"]] = stats["status"].get(info["status"], 0) + 1
        stats["truncated"] += int(info["truncated_at"] >= 0)
        stats["setup_games"] += int(info["setup"] > 0)
        if feats is None:
            flush()
            ntok_pending = 0
            if writer is not None:
                writer.add(key, info, None)
            if keep:
                kept[key] = (None, info)
            continue
        pend.append((key, feats, info))
        bins.append(feats["bin"])
        globs.append(feats["glob"])
        mvs.append(feats["kgpos"])
        ntok_pending += len(feats["kgpos"])
        stats["tokens"] += len(feats["kgpos"])
        if ntok_pending >= flush_at:
            flush()
            ntok_pending = 0
        if stats["games"] % 2000 == 0:
            el = time.time() - t0
            log(f"[{label}] {stats['games']}/{len(jobs)} games, {stats['tokens'] / el:.0f} tok/s")
    flush()
    stats["seconds"] = time.time() - t0
    return kept, stats


# --------------------------------------------------------------------------- salvage of an interrupted shard
ROWB = {"pt": DIM * 2, "pool": DIM * 2, "sc": NSC * 2, "meta": 6}


def salvage(d: Path, jobs, pool, net):
    """Keep the complete-game prefix of an interrupted shard (no games.json). Every kept game's stored
    (time, point, kg index) rows must equal a fresh recomputation from its SGF; the last two kept games with
    tokens are re-extracted and compared numerically. Returns (games, tokens, n_jobs_done, report)."""
    sizes = {k: (d / f"{k}.bin").stat().st_size for k in ROWB}
    n_common = min(sizes[k] // ROWB[k] for k in ROWB)
    meta_mm = np.fromfile(d / "meta.bin", dtype=np.int16, count=n_common * 3).reshape(n_common, 3)
    games, n, k = [], 0, 0
    for key, meta, info in pool.imap(count_job, jobs, chunksize=16):
        m = 0 if meta is None else len(meta)
        if n + m > n_common:
            break
        if m and not np.array_equal(meta_mm[n:n + m], meta):
            raise RuntimeError(f"stored meta differs from recomputation at game {k} ({key})")
        games.append(dict(info, key=key, start=n, n=m))
        n += m
        k += 1
    if k == 0:
        raise RuntimeError("nothing to salvage")
    with_tok = [i for i in range(k) if games[i]["n"] > 0][-2:]
    kept, _ = process([jobs[i] for i in with_tok], pool, net, writer=None, keep=True, label="salvage-check")
    worst = {"pt_cos_min": 1.0, "pool_cos_min": 1.0, "logp_max_abs": 0.0}
    for i in with_tok:
        g = games[i]
        arr, _info = kept[g["key"]]
        a, b = g["start"], g["start"] + g["n"]
        for name, idx, dim in (("pt", 0, DIM), ("pool", 1, DIM)):
            st = np.fromfile(d / f"{name}.bin", dtype=np.float16, count=(b - a) * dim, offset=a * dim * 2).reshape(-1, dim).astype(np.float32)
            nw = arr[idx].astype(np.float32)
            cos = (st * nw).sum(1) / np.maximum(np.linalg.norm(st, axis=1) * np.linalg.norm(nw, axis=1), 1e-9)
            worst[f"{name}_cos_min"] = min(worst[f"{name}_cos_min"], float(cos.min()))
        sc = np.fromfile(d / "sc.bin", dtype=np.float16, count=(b - a) * NSC, offset=a * NSC * 2).reshape(-1, NSC).astype(np.float32)
        worst["logp_max_abs"] = max(worst["logp_max_abs"], float(np.abs(sc[:, 0] - arr[2][:, 0]).max()))
    if not (worst["pt_cos_min"] >= 0.999 and worst["pool_cos_min"] >= 0.999 and worst["logp_max_abs"] <= 0.02):
        raise RuntimeError(f"salvage numeric check failed: {worst}")
    for name in ROWB:
        os.truncate(d / f"{name}.bin", n * ROWB[name])
    return games, n, k, dict(worst, salvaged_games=k, salvaged_tokens=n, bytes_on_disk_tokens=n_common)


# --------------------------------------------------------------------------- gate
def _ref_featurize(job):
    """hslft reference featurisation (infer_feats.featurize, SGF route) in a pool worker."""
    import infer_feats as IF
    key, sgf, hd = job
    try:
        return IF.featurize({"key": key, "src": ("sgf", sgf), "hd": hd})[1]
    except Exception:  # noqa: BLE001
        return None


def gate(pool, net, rows: CsvRows, out: Path, rank_dev):
    import torch
    from go_stage1.store import open_store
    from go_stage2.data import game_moves, store_game

    rng = np.random.default_rng(20261112)
    res = {"profile": PROFILE, "checkpoint_sha256": H.CKPT_SHA256, "load_mode": net.mode}
    # (c) leakage
    harness = json.loads((XEVAL / "handles.json").read_text())
    _, st = open_store(STORE, "train")
    train_handles = st.handles
    hset = set(harness)
    res["leak_handles"] = int(len(hset & set(train_handles)))
    man = json.loads((XEVAL / "manifest.json").read_text())
    hplayers = {it["player"] for p in man["pools"] for it in p["candidates"] + p["questions"]}
    res["leak_players"] = int(len(hplayers & set(st.players)))
    # samples
    rj = real_jobs()
    s_real = [rj[i] for i in rng.choice(len(rj), 32, replace=False)]
    s_h = [harness[i] for i in rng.choice(len(harness), 32, replace=False)]
    tr_idx = np.sort(rng.choice(len(train_handles), 300, replace=False))
    s_t = [train_handles[i] for i in tr_idx]
    got = rows.get_many(s_h + s_t)
    jobs = [(k, s, c, hd_of(s)) for k, s, c in s_real] + [(h, got[h][0], got[h][1], hd_of(got[h][0])) for h in s_h + s_t]
    # my pipeline in fp32 (lp kept before fp16 storage): re-run featurize + net, capturing fp32 sc
    kept, _ = process(jobs, pool, net, writer=None, keep=True, label="gate")
    # (b) alignment on the 300 train games
    align_ok, align_n, align_bad = 0, 0, []
    for i, h in zip(tr_idx, s_t):
        arr, info = kept[h]
        times, points = game_moves(*store_game(st, int(i))[:3], bool(st.target_black[int(i)]))
        times, points = times[:MAX_TOK], points[:MAX_TOK]
        align_n += 1
        if arr is not None and np.array_equal(arr[3][:, 0].astype(np.int64), times) and np.array_equal(arr[3][:, 1].astype(np.int64), points):
            align_ok += 1
        elif len(align_bad) < 5:
            align_bad.append({"n_mine": 0 if arr is None else int(len(arr[3])), "n_store": int(len(times)), "status": info["status"]})
    res["alignment"] = {"games": align_n, "identical": align_ok, "frac": align_ok / max(align_n, 1), "examples": align_bad}
    # (a) policy vs hslft reference on 96 games
    meta = net.meta
    diffs, legal_mis, n_games, n_pos, ref_fail = [], 0, 0, 0, 0
    refs = pool.map(_ref_featurize, [(key, sgf, hd) for key, sgf, _c, hd in jobs[:96]], chunksize=1)
    for (key, sgf, color, hd), feats in zip(jobs[:96], refs):
        arr, info = kept[key]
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
                logits = H.policy_forward(net.model, xb, gb, meta.expand(xb.shape[0], -1))[:, H.POLICY_MAIN]
            lp = H.masked_log_softmax(logits, legal).gather(1, mv.view(-1, 1)).squeeze(1).float().cpu().numpy()
        mine = arr[2][:, 0].astype(np.float64)
        diffs.append(np.abs(mine - lp))
        nl = legal[:, :361].sum(1).float().cpu().numpy() / 361.0
        legal_mis += int(np.sum(np.abs(nl - arr[2][:, 7]) > 1e-6))
        n_games += 1
        n_pos += len(lp)
    d = np.concatenate(diffs) if diffs else np.array([np.inf])
    # fp16 storage error of the stored log-prob (informative)
    res["policy"] = {"games": n_games, "positions": n_pos, "ref_or_mine_failed": ref_fail, "max_abs_diff": float(d.max()),
                     "mean_abs_diff": float(d.mean()), "p99_abs_diff": float(np.quantile(d, 0.99)), "legal_count_mismatch": legal_mis}
    fp16_err = np.concatenate([np.abs(a[2][:, 0] - a[2][:, 0].astype(np.float16).astype(np.float32)) for a, _ in kept.values() if a is not None])
    res["fp16_storage_logp_err_max"] = float(fp16_err.max())
    res["checks"] = {"policy_max": res["policy"]["max_abs_diff"] <= 0.01, "policy_mean": res["policy"]["mean_abs_diff"] <= 0.001,
                     "legal_counts": legal_mis == 0, "policy_games": n_games >= 90,
                     "alignment": res["alignment"]["frac"] >= 0.99, "leak_handles": res["leak_handles"] == 0,
                     "leak_players": res["leak_players"] == 0}
    res["pass"] = all(res["checks"].values())
    (out / "gate.json").write_text(json.dumps(res, indent=1) + "\n")
    log("GATE", json.dumps(res["checks"]), "PASS" if res["pass"] else "FAIL")
    return res["pass"]


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--groups", default="real,harness,train")
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--resume-partial", action="store_true", help="salvage interrupted shards (complete-game prefix, verified)")
    ap.add_argument("--salvage-only", action="store_true", help="with --resume-partial: close the salvaged prefix, extract nothing")
    ap.add_argument("--salvage-strict", action="store_true", help="with --resume-partial: a failed salvage exits (rc 6) instead of re-extracting the shard")
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run inside Slurm")
    pool = mp.get_context("fork").Pool(args.workers)  # fork before CUDA
    import torch
    torch.set_num_threads(2)
    dev = torch.device("cuda", 0)
    torch.backends.cudnn.benchmark = True
    net = Net(dev, args.batch, verify=(args.rank == 0))
    rows = CsvRows()
    args.out.mkdir(parents=True, exist_ok=True)
    gate_path = args.out / "gate.json"
    if args.rank == 0 and not args.no_gate and not gate_path.exists():
        gate(pool, net, rows, args.out, dev)
    summary = {}
    for group in args.groups.split(","):
        d = args.out / group / f"r{args.rank:03d}"
        if (d / "done.json").exists():
            log(group, "already done")
            continue
        if group == "train" and not args.no_gate:
            while not gate_path.exists():
                time.sleep(10)
            if not json.loads(gate_path.read_text())["pass"]:
                log("gate failed: not extracting the training store")
                sys.exit(3)
        jobs, total = jobs_for(group, args.rank, args.world, rows)
        log(group, f"rank {args.rank}/{args.world}: {len(jobs)} of {total} games")
        w, todo, salv = None, jobs, None
        if args.resume_partial and (d / "pt.bin").exists():
            try:
                games, ntok, kdone, salv = salvage(d, jobs, pool, net)
                w, todo = Writer(d, resume=(games, ntok)), jobs[kdone:]
                log(group, "salvaged", json.dumps(salv))
            except Exception as exc:  # noqa: BLE001 - start the shard afresh
                if args.salvage_strict:
                    log(group, f"salvage failed ({type(exc).__name__}: {exc}); --salvage-strict: exiting")
                    sys.exit(6)
                log(group, f"salvage failed ({type(exc).__name__}: {exc}); extracting the shard afresh")
                w, todo, salv = None, jobs, {"failed": f"{type(exc).__name__}: {exc}"}
        if args.salvage_only:  # close the verified prefix as a (partial) shard; nothing new is extracted
            if salv is None or "failed" in salv:
                log(group, "salvage-only: nothing salvaged")
                sys.exit(5)
            todo = []
        if w is None:
            w = Writer(d)
        _, stats = process(todo, pool, net, writer=w, label=f"{group} r{args.rank}")
        stats["partial_shard"] = bool(args.salvage_only)
        stats["salvage"] = salv
        stats["fp16_fallback_batches"] = net.fallbacks
        w.close({"group": group, "rank": args.rank, "world": args.world, "total_games": total, "stats": stats,
                 "profile": PROFILE, "checkpoint_sha256": H.CKPT_SHA256, "job": os.environ.get("SLURM_JOB_ID"),
                 "host": os.uname().nodename})
        summary[group] = stats
        log(group, "done", json.dumps({k: v for k, v in stats.items() if k != "status"}), json.dumps(stats["status"]))
    pool.close()
    pool.join()


if __name__ == "__main__":
    main()
