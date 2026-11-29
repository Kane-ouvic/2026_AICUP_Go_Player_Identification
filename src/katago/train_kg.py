#!/usr/bin/env python3
"""kgstyle: GE2E sequence model over cached frozen-HumanSL move tokens (PLAN.md section 2).

  python train_kg.py --tokens <W>/tokens --run-dir <W>/runs/<name> --name <name> [--k-moves 64 --open-prob 0.8 ...]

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
    def __init__(self, tt, games, players, ranks, *, n_players, m_games, k_moves, steps, seed, open_prob):
        self.tt, self.games, self.players, self.ranks = tt, games, players, ranks
        self.n, self.m, self.k, self.steps, self.seed, self.open_prob = n_players, m_games, k_moves, steps, seed, open_prob
        self.epoch = 0

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(self.seed + 1000 * self.epoch + wid)
        for _ in range(self.steps // nw):
            chosen = rng.choice(self.players, self.n, replace=False)
            items, labels, ranks = [], [], []
            for local, p in enumerate(chosen):
                for g in rng.choice(self.games[p], self.m, replace=False):
                    g = int(g)
                    n = int(self.tt.n[g])
                    if n > self.k:
                        off = 0 if rng.random() < self.open_prob else int(rng.integers(n - self.k + 1))
                    else:
                        off = 0
                    items.append(self.tt.get(g, off, off + self.k))
                    labels.append(local)
                    ranks.append(self.ranks[g])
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
def train(args, config):
    run = Path(args.run_dir)
    dev = torch.device("cuda")
    state_path = run / "last.pt"
    resume = state_path.exists()
    if resume:
        if json.loads((run / "config.json").read_text())["config"] != config:
            raise ValueError("resume with a different configuration")
    else:
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps({
            "config": config, "name": args.name, "tokens": str(Path(args.tokens).resolve()),
            "store": str(STORE), "store_meta_sha256": sha256_file(STORE / "meta.json"),
            "script": str(Path(__file__).resolve()), "script_sha256": sha256_file(Path(__file__).resolve()),
            "kgdata_sha256": sha256_file(CODE / "kgdata.py"), "torch": torch.__version__}, indent=2, sort_keys=True) + "\n")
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
    ds = Batches(tt, games, players, ranks, n_players=config["n_players"], m_games=config["m_games"], k_moves=config["k_moves"],
                 steps=config["steps_per_epoch"], seed=config["seed"], open_prob=config["open_prob"])
    nw = config["num_workers"]
    loader = DataLoader(ds, batch_size=None, num_workers=nw, pin_memory=True, multiprocessing_context="fork", prefetch_factor=4)
    log(json.dumps({"name": args.name, "train_players": int(len(players)), "dev_players": len(dev_players),
                    "parameters": sum(p.numel() for p in model.parameters()), "token_games": int((tt.n > 0).sum())}))
    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        ds.epoch = epoch
        t0 = time.time()
        sums = {"loss": 0.0, "ge2e": 0.0, "rank": 0.0, "acc": 0.0}
        steps = 0
        for b in loader:
            step = epoch * config["steps_per_epoch"] + steps
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step, total, config["learning_rate"], config["warmup_steps"])
            tens = to_dev(b, dev)
            rk = b["rank"].to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb, rlog = model(*tens)
            emb = emb.float()
            ge2e, acc = crit(emb.view(config["n_players"], config["m_games"], -1))
            known = rk >= 0
            rloss = F.cross_entropy(rlog.float()[known], rk[known]) if known.any() else rlog.sum() * 0
            loss = ge2e + config["rank_weight"] * rloss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, config["grad_clip"])
            opt.step()
            v = loss.item()
            if not math.isfinite(v):
                raise FloatingPointError(f"non-finite loss epoch {epoch + 1} step {steps + 1}")
            for k_, x in (("loss", v), ("ge2e", ge2e.item()), ("rank", rloss.item()), ("acc", acc.item())):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--name", required=True)
    for k, v in DEFAULT.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = vars(ap.parse_args())
    args = argparse.Namespace(tokens=a.pop("tokens"), run_dir=a.pop("run_dir"), name=a.pop("name"))
    config = dict(a)
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run inside Slurm")
    torch.backends.cuda.matmul.allow_tf32 = True
    if not (Path(args.run_dir) / "complete.json").exists():
        train(args, config)
    if not (Path(args.run_dir) / "real" / "receipt.json").exists():
        final_embed(args, config)


if __name__ == "__main__":
    main()
