#!/usr/bin/env python3
"""kgext: train_kg.py (kgstyle) + external players mixed into the GE2E batches (kgext PLAN.md section 3).

  python train_kg2.py --tokens <W>/tokens --run-dir <W>/runs/<name> --name <name> [--k-moves 64 --open-prob 0.8 ...]
                      [--ext-tokens <X>/tokens --ext-frac 0.5 --ext-loss separate|joint [--ext-manifest DIR]]

Without the --ext-* options this script is train_kg.py: same config.json["config"], batches, losses, dev
evaluation, checkpoints and final embeddings (ext keys are recorded only when used). With them (train3 semantics):
round(ext_frac * n_players) players per batch come from the external token group <ext-tokens>/ext (players = the
manifest's players with >= m_games token games; never dev), sampled after the competition players from the same
RNG, labels n_comp..n-1; their rows carry rank -1, so the rank auxiliary loss uses competition rows only.
--ext-loss separate: GE2E over competition rows and over external rows, weighted n_comp/n and n_ext/n (shared w/b);
joint: one GE2E over all n players. sc statistics, dev split and episodes use competition data only.

Original train_kg.py description:

Same batch structure / crops / optimiser / dev hold-out / best-few checkpoint rule as encoders/train2.py
(its few_episode and FEW_LAYOUT are imported; dev_split / dev_episode / score_episode from the frozen release).
After training, best_few.pt embeds the harness games (t1 npz format: keys, valid, <name>-few_sym0/_tta) and the
real new-pool games (embeddings_{pub2,priv2}.npz in the reopen key format). No symmetry TTA: _tta = _sym0.
Resubmitting the same command resumes from last.pt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

CODE = Path(__file__).resolve().parent
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402

from go_stage1.store import open_store, sha256_file  # noqa: E402
from go_stage2.data import RANKS, dev_episode, dev_split, player_games, rank_of_handle  # noqa: E402
from go_stage2.episodes import prototype, score_episode, similarity_matrix  # noqa: E402
from go_stage2.model import GE2ELoss, sinusoidal  # noqa: E402
from go_stage2.train import lr_at  # noqa: E402
from train2 import FEW_LAYOUT, few_episode, official  # noqa: E402,F401
import kgdata as KD  # noqa: E402

EXT_DEFAULT = {"ext_tokens": "", "ext_frac": 0.0, "ext_loss": "separate", "ext_manifest": ""}
EXT_LOSSES = ("separate", "joint")

STORE = GP.path("store")
XEVAL = GP.path("harness_xeval")
REAL_REF = GP.path("real_ref")
DEFAULT = {"epochs": 30, "steps_per_epoch": 2000, "n_players": 32, "m_games": 8, "k_moves": 64, "open_prob": 0.8,
           "learning_rate": 3e-4, "weight_decay": 0.01, "warmup_steps": 500, "rank_weight": 0.1, "grad_clip": 1.0,
           "seed": 54, "num_workers": 8, "dev_players": 300, "dev_min_games": 60, "dev_support": 40, "dev_query": 10,
           "few_support": 10, "eval_max_moves": 256, "log_interval": 200,
           "d_model": 256, "layers": 4, "heads": 8, "ff": 1024, "embed_dim": 256, "dropout": 0.1, "max_time": 512}
MODEL_KEYS = ("d_model", "layers", "heads", "ff", "embed_dim", "dropout", "max_time")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- external players (train3 semantics)
def ext_players_per_batch(ext, n_players):
    """train3.ext_players_per_batch with --ext-tokens in place of --ext-store."""
    frac, root, mode = float(ext["ext_frac"]), str(ext["ext_tokens"] or ""), ext["ext_loss"]
    if mode not in EXT_LOSSES:
        raise ValueError(f"ext_loss must be one of {EXT_LOSSES}")
    if frac == 0:
        if root or mode != EXT_DEFAULT["ext_loss"] or ext.get("ext_manifest"):
            raise ValueError("--ext-tokens/--ext-loss/--ext-manifest need --ext-frac > 0")
        return 0
    if not root:
        raise ValueError("--ext-frac needs --ext-tokens")
    if not 0 < frac <= 1:
        raise ValueError("ext_frac must be in (0, 1]")
    n_ext = int(round(frac * n_players))
    if n_ext < 2 or n_players - n_ext == 1:
        raise ValueError(f"ext_frac {frac} gives {n_ext} external / {n_players - n_ext} competition players; "
                         "each non-empty group needs >= 2")
    return n_ext


def mixed_ge2e(criterion, emb, n_comp, n_ext, m_games, mode):
    """train3.mixed_ge2e (copied): GE2E on a batch whose first n_comp players are competition players."""
    split = n_comp * m_games
    if mode == "joint":
        loss, acc = criterion(emb.view(n_comp + n_ext, m_games, -1))
        with torch.no_grad():
            sim = criterion.similarity(emb.detach().view(n_comp + n_ext, m_games, -1))
            sim = sim.reshape((n_comp + n_ext) * m_games, -1)
            labels = torch.arange(n_comp + n_ext, device=emb.device).repeat_interleave(m_games)
            hit = (sim.argmax(1) == labels).float()
        extra = {"acc_comp": hit[:split].mean().item() if n_comp else 0.0, "acc_ext": hit[split:].mean().item()}
        return loss, acc, extra
    if n_comp == 0:
        loss_e, acc_e = criterion(emb.view(n_ext, m_games, -1))
        return loss_e, acc_e, {"ge2e_comp": 0.0, "ge2e_ext": loss_e.item(), "acc_comp": 0.0,
                               "acc_ext": acc_e.item()}
    loss_c, acc_c = criterion(emb[:split].view(n_comp, m_games, -1))
    loss_e, acc_e = criterion(emb[split:].view(n_ext, m_games, -1))
    total = n_comp + n_ext
    loss = (n_comp * loss_c + n_ext * loss_e) / total
    acc = (n_comp * acc_c + n_ext * acc_e) / total
    return loss, acc, {"ge2e_comp": loss_c.item(), "ge2e_ext": loss_e.item(), "acc_comp": acc_c.item(),
                       "acc_ext": acc_e.item()}


class ExtTokens:
    """External token group <root>/ext + the subset manifest: local entry index -> token slice, players."""

    def __init__(self, root, manifest_dir, m_games):
        self.g = KD.TokenGroup(root, "ext")
        z = np.load(Path(manifest_dir) / "entries.npz")
        keys = [str(k) for k in z["key"].tolist()]
        player = np.asarray(z["player"], np.int64)
        self.n = np.array([self.g.index[k][2] if k in self.g.index else 0 for k in keys], np.int64)
        self.loc = [self.g.index.get(k) for k in keys]
        uniq, inv = np.unique(player, return_inverse=True)
        games = [[] for _ in uniq]
        for i in np.nonzero(self.n > 0)[0]:
            games[inv[i]].append(i)
        self.games = [np.array(g, np.int64) for g in games]
        self.players = np.array([j for j, g in enumerate(self.games) if len(g) >= m_games], np.int64)
        self.entries = len(keys)
        self.token_entries = int((self.n > 0).sum())

    def get(self, i, lo=0, hi=None):
        s, a, n = self.loc[i]
        hi = n if hi is None else min(hi, n)
        g = self.g
        return (g.pt[s][a + lo:a + hi], g.pool[s][a + lo:a + hi], g.sc[s][a + lo:a + hi], g.meta[s][a + lo:a + hi])


def ext_fingerprint(root, manifest_dir):
    """sha256 over the manifest summary and every ext shard's done.json (resume / provenance check)."""
    h = hashlib.sha256((Path(manifest_dir) / "subset.json").read_bytes())
    for dj in sorted((Path(root) / "ext").glob("r*/done.json")):
        h.update(dj.read_bytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- model
class KGSeq(nn.Module):
    def __init__(self, d_model, layers, heads, ff, embed_dim, dropout, max_time):
        super().__init__()
        self.cfg = {"d_model": d_model, "layers": layers, "heads": heads, "ff": ff, "embed_dim": embed_dim,
                    "dropout": dropout, "max_time": max_time}
        self.ln_pt = nn.LayerNorm(KD.DIM)
        self.ln_pool = nn.LayerNorm(KD.DIM)
        self.register_buffer("sc_mean", torch.zeros(KD.NSC))
        self.register_buffer("sc_std", torch.ones(KD.NSC))
        self.token_proj = nn.Linear(2 * KD.DIM + KD.NSC, d_model)
        self.point_embed = nn.Embedding(KD.NO_MOVE + 1, d_model)
        self.token_norm = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, embed_dim)
        self.rank_head = nn.Linear(embed_dim, len(RANKS))

    def forward(self, pt, pool, sc, points, times, mask):
        s = ((sc.float() - self.sc_mean) / self.sc_std).clamp(-10, 10)
        x = torch.cat([self.ln_pt(pt.float()), self.ln_pool(pool.float()), s], dim=-1)
        tok = self.token_norm(self.token_proj(x) + self.point_embed(points))
        tok = tok + sinusoidal(times, tok.size(-1), self.cfg["max_time"])
        attend = mask.clone()
        attend[:, 0] |= ~mask.any(1)
        out = self.final_norm(self.transformer(tok, src_key_padding_mask=~attend))
        w = mask.float().unsqueeze(-1)
        pooled = (out * w).sum(1) / w.sum(1).clamp(min=1.0)
        emb = F.normalize(self.head(pooled), dim=-1)
        return emb, self.rank_head(emb)


# --------------------------------------------------------------------------- data
class TrainTokens:
    """Store game index -> token slice of the 'train' group (shards are contiguous store blocks)."""

    def __init__(self, tokens_root, store):
        self.g = KD.TokenGroup(tokens_root, "train")
        handles = store.handles
        self.n = np.array([self.g.index[h][2] if h in self.g.index else 0 for h in handles], np.int64)
        self.loc = [self.g.index.get(h) for h in handles]
        self.handles = handles

    def get(self, i, lo=0, hi=None):
        s, a, n = self.loc[i]
        hi = n if hi is None else min(hi, n)
        g = self.g
        return (g.pt[s][a + lo:a + hi], g.pool[s][a + lo:a + hi], g.sc[s][a + lo:a + hi], g.meta[s][a + lo:a + hi])


class Batches(IterableDataset):
    def __init__(self, tt, games, players, ranks, *, n_players, m_games, k_moves, steps, seed, open_prob, ext=None, n_ext=0):
        self.tt, self.games, self.players, self.ranks = tt, games, players, ranks
        self.n, self.m, self.k, self.steps, self.seed, self.open_prob = n_players, m_games, k_moves, steps, seed, open_prob
        self.epoch = 0
        self.ext, self.n_ext, self.n_comp = (ext if n_ext else None), n_ext, n_players - n_ext
        if n_ext and len(ext.players) < n_ext:
            raise ValueError("not enough external players with m_games token games")

    def _crop(self, src, g, rng):
        n = int(src.n[g])
        if n > self.k:
            off = 0 if rng.random() < self.open_prob else int(rng.integers(n - self.k + 1))
        else:
            off = 0
        return src.get(g, off, off + self.k)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(self.seed + 1000 * self.epoch + wid)
        for _ in range(self.steps // nw):
            chosen = rng.choice(self.players, self.n_comp, replace=False)
            items, labels, ranks = [], [], []
            for local, p in enumerate(chosen):
                for g in rng.choice(self.games[p], self.m, replace=False):
                    g = int(g)
                    items.append(self._crop(self.tt, g, rng))
                    labels.append(local)
                    ranks.append(self.ranks[g])
            if self.n_ext:  # external players follow the competition players: labels n_comp..n-1, rank -1
                for local, p in enumerate(rng.choice(self.ext.players, self.n_ext, replace=False), self.n_comp):
                    for g in rng.choice(self.ext.games[p], self.m, replace=False):
                        items.append(self._crop(self.ext, int(g), rng))
                        labels.append(local)
                        ranks.append(-1)
            b = KD.collate(items, self.k)
            out = {k: torch.from_numpy(v) for k, v in b.items()}
            out["player"] = torch.tensor(labels)
            out["rank"] = torch.tensor(np.array(ranks))
            yield out


def to_dev(b, dev):
    return [b[k].to(dev, non_blocking=True) for k in ("pt", "pool", "sc", "points", "times", "mask")]


@torch.no_grad()
def embed_items(model, getter, keys, lengths, dev, *, max_moves=256, batch=128):
    """Embed games given getter(key, hi) -> token arrays; returns (len(keys), E) float32 (zero rows for n == 0)."""
    model.eval()
    out = np.zeros((len(keys), model.cfg["embed_dim"]), np.float32)
    order = [i for i in np.argsort(np.minimum(lengths, max_moves), kind="stable") if lengths[i] > 0]
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        b = KD.collate([getter(keys[i], max_moves) for i in idx])
        tens = to_dev({k: torch.from_numpy(v) for k, v in b.items()}, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb = model(*tens)[0]
        out[idx] = emb.float().cpu().numpy()
    return out


def evaluate_dev(model, tt, support, queries, f_support, f_queries, dev, max_moves):
    """train2.evaluate_dev with token embeddings (cosine ranking, support games only)."""
    indices = sorted({g for gs in support.values() for g in gs} | {g for _, gs in queries for g in gs} |
                     {g for gs in f_support.values() for g in gs} | {g for _, _, gs in f_queries for g in gs})
    emb = embed_items(model, lambda i, hi: tt.get(i, 0, hi), indices, tt.n[indices], dev, max_moves=max_moves)
    row = {g: i for i, g in enumerate(indices)}
    names = sorted(support)
    results, _ = score_episode({p: emb[[row[g] for g in support[p]]] for p in names},
                               [emb[[row[g] for g in gs]] for _, gs in queries],
                               [p for p, _ in queries], names, variants=("cosine",))
    f_names = sorted(f_support)
    position = {p: i for i, p in enumerate(f_names)}
    centroids = np.stack([prototype(emb[[row[g] for g in f_support[p]]]) for p in f_names])
    q = np.stack([prototype(emb[[row[g] for g in gs]]) for _, _, gs in f_queries])
    sim = similarity_matrix(q, centroids)
    by_k = {}
    for i, (p, k, _gs) in enumerate(f_queries):
        t = position[p]
        rank0 = int((sim[i] > sim[i, t]).sum() + ((sim[i] == sim[i, t]) & (np.arange(sim.shape[1]) < t)).sum())
        by_k.setdefault(k, []).append(official(rank0))
    few = {f"k{k}": float(np.mean(v)) for k, v in sorted(by_k.items())}
    few["mean"] = float(np.mean(list(few.values())))
    return results["cosine"], few


def sc_stats(tt, games, seed, n_tok=200_000):
    rng = np.random.default_rng(seed + 31)
    pick = rng.choice(games, 4000, replace=False)
    rows = np.concatenate([np.asarray(tt.get(int(g))[2], np.float32) for g in pick])
    rows = rows[rng.permutation(len(rows))[:n_tok]]
    mean, std = rows.mean(0), rows.std(0)
    return mean, np.maximum(std, 1e-3)


# --------------------------------------------------------------------------- train
def batch_loss(model, crit, b, dev, config, n_comp, n_ext):
    """train_kg.py's step loss; with n_ext == 0 the same operations in the same order."""
    tens = to_dev(b, dev)
    rk = b["rank"].to(dev, non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        emb, rlog = model(*tens)
    emb = emb.float()
    extra = {}
    if n_ext:
        ge2e, acc, extra = mixed_ge2e(crit, emb, n_comp, n_ext, config["m_games"], config["ext_loss"])
    else:
        ge2e, acc = crit(emb.view(config["n_players"], config["m_games"], -1))
    known = rk >= 0  # external rows carry rank -1: the rank CE sees competition rows only (train3)
    rloss = F.cross_entropy(rlog.float()[known], rk[known]) if known.any() else rlog.sum() * 0
    loss = ge2e + config["rank_weight"] * rloss
    return loss, ge2e, rloss, acc, extra


def split_config(a):
    """argparse dict -> (config, ext options). Ext keys enter config only when used (train3 convention)."""
    ext = {k: a.pop(k) for k in EXT_DEFAULT}
    config = dict(a)
    n_ext = ext_players_per_batch(ext, config["n_players"])
    if n_ext:
        root = str(Path(ext["ext_tokens"]).resolve())
        man = str(Path(ext["ext_manifest"] or Path(root) / "subset").resolve())
        config |= {"ext_tokens": root, "ext_frac": float(ext["ext_frac"]), "ext_loss": ext["ext_loss"], "ext_manifest": man}
    return config, n_ext


def train(args, config, n_ext=0):
    run = Path(args.run_dir)
    dev = torch.device("cuda")
    state_path = run / "last.pt"
    resume = state_path.exists()
    n_comp = config["n_players"] - n_ext
    ext_fp = ext_fingerprint(config["ext_tokens"], config["ext_manifest"]) if n_ext else None
    if resume:
        saved = json.loads((run / "config.json").read_text())
        if saved["config"] != config:
            raise ValueError("resume with a different configuration")
        if n_ext and saved.get("ext_fingerprint") != ext_fp:
            raise ValueError("resume with different external tokens")
    else:
        run.mkdir(parents=True)
        record = {
            "config": config, "name": args.name, "tokens": str(Path(args.tokens).resolve()),
            "store": str(STORE), "store_meta_sha256": sha256_file(STORE / "meta.json"),
            "script": str(Path(__file__).resolve()), "script_sha256": sha256_file(Path(__file__).resolve()),
            "kgdata_sha256": sha256_file(CODE / "kgdata.py"), "torch": torch.__version__}
        if n_ext:
            record |= {"ext_fingerprint": ext_fp, "ext_players_per_batch": n_ext, "comp_players_per_batch": n_comp}
        (run / "config.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    _, store = open_store(STORE, "train")
    tt = TrainTokens(args.tokens, store)
    train_players, dev_players = dev_split(store, seed=config["seed"], n_dev=config["dev_players"], min_games=config["dev_min_games"])
    support, queries = dev_episode(store, dev_players, seed=config["seed"], support_games=config["dev_support"], query_games=config["dev_query"])
    f_support, f_queries = few_episode(store, dev_players, seed=config["seed"], support_games=config["few_support"])
    games_all = player_games(store)
    games = [g[tt.n[g] > 0] for g in games_all]
    players = np.array([p for p in train_players if len(games[p]) >= config["m_games"]], np.int64)
    ranks = np.array([rank_of_handle(h) for h in store.handles], np.int64)
    dev_games = sorted({g for gs in support.values() for g in gs} | {g for _, gs in queries for g in gs} |
                       {g for gs in f_support.values() for g in gs} | {g for _, _, gs in f_queries for g in gs})
    if int((tt.n[dev_games] == 0).sum()):
        log(f"WARNING: {int((tt.n[dev_games] == 0).sum())} dev games without tokens")
    dev_set = set(int(p) for p in dev_players)
    if any(int(p) in dev_set for p in players):
        raise AssertionError("dev player in training players")
    model = KGSeq(**{k: config[k] for k in MODEL_KEYS}).to(dev)
    if not resume:
        mean, std = sc_stats(tt, np.concatenate([games[p] for p in players]), config["seed"])
        model.sc_mean.copy_(torch.from_numpy(mean))
        model.sc_std.copy_(torch.from_numpy(std))
    crit = GE2ELoss().to(dev)
    params = list(model.parameters()) + list(crit.parameters())
    opt = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    total = config["epochs"] * config["steps_per_epoch"]
    history, best, best_few, start_epoch = [], -1.0, -1.0, 0
    if resume:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        crit.load_state_dict(st["criterion"])
        opt.load_state_dict(st["optimizer"])
        history, best, best_few, start_epoch = st["history"], st["best"], st["best_few"], st["epoch"]
        log(f"resumed after epoch {start_epoch}")
    ext = ExtTokens(config["ext_tokens"], config["ext_manifest"], config["m_games"]) if n_ext else None
    ds = Batches(tt, games, players, ranks, n_players=config["n_players"], m_games=config["m_games"], k_moves=config["k_moves"],
                 steps=config["steps_per_epoch"], seed=config["seed"], open_prob=config["open_prob"], ext=ext, n_ext=n_ext)
    nw = config["num_workers"]
    loader = DataLoader(ds, batch_size=None, num_workers=nw, pin_memory=True, multiprocessing_context="fork", prefetch_factor=4)
    summary = {"name": args.name, "train_players": int(len(players)), "dev_players": len(dev_players),
               "parameters": sum(p.numel() for p in model.parameters()), "token_games": int((tt.n > 0).sum())}
    if n_ext:
        summary |= {"ext_players": int(len(ext.players)), "ext_entries": ext.entries, "ext_token_entries": ext.token_entries,
                    "ext_per_batch": n_ext, "comp_per_batch": n_comp, "ext_loss": config["ext_loss"]}
    log(json.dumps(summary))
    ext_keys = (() if not n_ext else ("ge2e_comp", "ge2e_ext", "acc_comp", "acc_ext")
                if config["ext_loss"] == "separate" else ("acc_comp", "acc_ext"))
    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        ds.epoch = epoch
        t0 = time.time()
        sums = {"loss": 0.0, "ge2e": 0.0, "rank": 0.0, "acc": 0.0}
        sums |= {k_: 0.0 for k_ in ext_keys}
        steps = 0
        for b in loader:
            step = epoch * config["steps_per_epoch"] + steps
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step, total, config["learning_rate"], config["warmup_steps"])
            loss, ge2e, rloss, acc, extra = batch_loss(model, crit, b, dev, config, n_comp, n_ext)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, config["grad_clip"])
            opt.step()
            v = loss.item()
            if not math.isfinite(v):
                raise FloatingPointError(f"non-finite loss epoch {epoch + 1} step {steps + 1}")
            for k_, x in (("loss", v), ("ge2e", ge2e.item()), ("rank", rloss.item()), ("acc", acc.item()), *extra.items()):
                sums[k_] += x
            steps += 1
            if steps % config["log_interval"] == 0:
                log(f"  ep{epoch + 1} step {steps} " + " ".join(f"{k_} {x / steps:.4f}" for k_, x in sums.items()) +
                    f" w {crit.w.item():.2f} b {crit.b.item():.2f} {(time.time() - t0) / 60:.1f} min")
            if steps >= config["steps_per_epoch"]:
                break
        if steps != config["steps_per_epoch"]:
            raise RuntimeError(f"epoch {epoch + 1} produced {steps} steps")
        dv, few = evaluate_dev(model, tt, support, queries, f_support, f_queries, dev, config["eval_max_moves"])
        rec = {"epoch": epoch + 1, "minutes": (time.time() - t0) / 60, **{k_: x / steps for k_, x in sums.items()},
               "dev_official": dv["official_exponential_top5"], "dev_top1": dv["top1_accuracy"],
               "few_mean": few["mean"], **{f"few_{k_}": x for k_, x in few.items() if k_ != "mean"}}
        history.append(rec)
        log(f"Epoch {epoch + 1}/{config['epochs']} " + json.dumps(rec))
        if dv["official_exponential_top5"] > best:
            best = dv["official_exponential_top5"]
            torch.save(model.state_dict(), run / "best_model.pt")
        if few["mean"] > best_few:
            best_few = few["mean"]
            torch.save(model.state_dict(), run / "best_few.pt")
        torch.save({"model": model.state_dict(), "criterion": crit.state_dict(), "optimizer": opt.state_dict(),
                    "history": history, "best": best, "best_few": best_few, "epoch": epoch + 1}, run / "last.pt.partial")
        os.replace(run / "last.pt.partial", state_path)
        (run / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    complete = {"best_dev_official": best, "best_epoch": max(history, key=lambda h: h["dev_official"])["epoch"],
                "best_few_dev": best_few, "best_few_epoch": max(history, key=lambda h: h["few_mean"])["epoch"],
                "dev_players": len(dev_players),
                "checkpoint_sha256": {p.name: sha256_file(p) for p in sorted(run.glob("*.pt")) if p.name != "last.pt"}}
    (run / "complete.json.partial").write_text(json.dumps(complete, indent=2, sort_keys=True) + "\n")
    os.replace(run / "complete.json.partial", run / "complete.json")
    return complete


# --------------------------------------------------------------------------- final embeddings
def final_embed(args, config):
    run = Path(args.run_dir)
    dev = torch.device("cuda")
    comp = json.loads((run / "complete.json").read_text())
    ck = run / "best_few.pt"
    sha = sha256_file(ck)
    if comp["checkpoint_sha256"].get("best_few.pt") != sha:
        raise RuntimeError("best_few.pt sha mismatch")
    model = KGSeq(**{k: config[k] for k in MODEL_KEYS}).to(dev)
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    name = f"{args.name}-few"
    t0 = time.time()
    # harness
    hg = KD.TokenGroup(args.tokens, "harness")
    handles = json.loads((XEVAL / "handles.json").read_text())
    lens = np.array([hg.n(h) for h in handles])
    emb = embed_items(model, lambda k, hi: hg.get(k, 0, hi), handles, lens, dev)
    valid = lens > 0
    hd = run / "harness"
    hd.mkdir(exist_ok=True)
    np.savez(hd / "shard-0-of-1.partial.npz", keys=np.array(handles), valid=valid, **{f"{name}_sym0": emb, f"{name}_tta": emb.copy()})
    os.replace(hd / "shard-0-of-1.partial.npz", hd / "shard-0-of-1.npz")
    minfo = {"name": name, "run_dir": str(run), "checkpoint": "best_few.pt", "sha256": sha, "best_epoch": comp["best_epoch"],
             "best_few_epoch": comp["best_few_epoch"], "best_dev_official": comp["best_dev_official"], "best_few_dev": comp["best_few_dev"],
             "family": "kgstyle", "tta": "none (tta array = sym0)"}
    (hd / "models.json").write_text(json.dumps({"models": [minfo], "aliases": {}}, indent=1) + "\n")
    (hd / "shard-0-of-1.json").write_text(json.dumps({"games": len(handles), "valid": int(valid.sum()), "wall_seconds": time.time() - t0,
                                                      "output_sha256": sha256_file(hd / "shard-0-of-1.npz"), "models": [minfo]}, indent=1) + "\n")
    # real pools, keys in the run-v3f reopen order
    rg = KD.TokenGroup(args.tokens, "real")
    rd = run / "real"
    rd.mkdir(exist_ok=True)
    real_info = {}
    for pref in ("pub2", "priv2"):
        ref = np.load(REAL_REF / f"embeddings_{pref}.npz", allow_pickle=True)
        keys = [str(k) for k in ref["keys"].tolist()]
        full = [f"{pref}|{k}" for k in keys]
        lens = np.array([rg.n(k) for k in full])
        e = embed_items(model, lambda k, hi: rg.get(k, 0, hi), full, lens, dev)
        np.savez_compressed(rd / f"embeddings_{pref}.partial.npz", keys=np.array(keys, dtype=object), valid=lens > 0,
                            **{f"{name}_tta": e, f"{name}_sym0": e.copy()})
        os.replace(rd / f"embeddings_{pref}.partial.npz", rd / f"embeddings_{pref}.npz")
        real_info[pref] = {"games": len(keys), "valid": int((lens > 0).sum()), "sha256": sha256_file(rd / f"embeddings_{pref}.npz")}
    (rd / "receipt.json").write_text(json.dumps({"status": "DONE", "models": [minfo], "pools": real_info,
                                                 "key_order_from": str(REAL_REF)}, indent=1) + "\n")
    log("final embeddings", json.dumps({"harness_valid": int(valid.sum()), "real": real_info}))


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--name", required=True)
    for k, v in DEFAULT.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    ap.add_argument("--ext-tokens", default=EXT_DEFAULT["ext_tokens"], help="token root holding ext/ shards (and subset/)")
    ap.add_argument("--ext-frac", type=float, default=EXT_DEFAULT["ext_frac"])
    ap.add_argument("--ext-loss", choices=EXT_LOSSES, default=EXT_DEFAULT["ext_loss"])
    ap.add_argument("--ext-manifest", default=EXT_DEFAULT["ext_manifest"], help="subset manifest dir (default <ext-tokens>/subset)")
    return ap


def main(argv=None):
    a = vars(parser().parse_args(argv))
    args = argparse.Namespace(tokens=a.pop("tokens"), run_dir=a.pop("run_dir"), name=a.pop("name"))
    config, n_ext = split_config(a)
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run inside Slurm")
    torch.backends.cuda.matmul.allow_tf32 = True
    if not (Path(args.run_dir) / "complete.json").exists():
        train(args, config, n_ext)
    if not (Path(args.run_dir) / "real" / "receipt.json").exists():
        final_embed(args, config)


if __name__ == "__main__":
    main()
