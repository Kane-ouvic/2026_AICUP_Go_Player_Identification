#!/usr/bin/env python3
"""Phase-3 training with optional external players (copy of train2.py).

Without the --ext-* options this script is train2.py: same batches, losses, dev evaluation,
checkpoints and config.json["config"] (the ext keys are only recorded when used).

E4 recipe (GE2E 32x8x32 + policy + rank auxiliaries, symmetry augmentation) with optional,
individually switchable additions:

  --aam-weight W   additive-angular-margin softmax over the training players, on the same batch
  --open-prob P    crop sampling: with probability P the k-move crop starts at move 0
  --init-from PT   fine-tune an existing checkpoint (AAM class weights start at class centroids)
  --blocks/--layers/...  model size (config-driven; t1core.load_model loads the result unchanged)
  --ext-store DIR  external store (build_ext_store.py; go-stage1-store-v1 'train' split)
  --ext-frac F     round(F * n_players) of each batch's players come from the external store
                   (players with >= m_games entries); the rest are sampled exactly as before
  --ext-loss M     separate: one GE2E over the competition players and one over the external
                   players, averaged with weights n_comp/n and n_ext/n (shared GE2E scale/bias);
                   joint: one GE2E over all n_players
External games carry rank -1, so the rank auxiliary loss sees competition games only; the policy
auxiliary loss uses every game; AAM (if enabled) uses competition rows only. Dev players and
both dev episodes come from the competition store only.

Checkpoints are plain PlayerStyleModel state dicts, exactly like stage-2 runs:
  best_model.pt  best score on the original dev episode (40 support / 10 query games)
  best_few.pt    best score on a few-game dev episode (10 support; queries of 1/2/3/5 games)
Dev players are held-out meta-train identities (deterministic by --seed); meta-val is never read.
Resubmitting the same command resumes from last.pt.
"""
from __future__ import annotations

import argparse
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

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)

from go_stage1.store import open_store, sha256_file  # noqa: E402
from go_stage1.train import seed_everything  # noqa: E402
from go_stage2.data import (SYMMETRY, collate_games, dev_episode, dev_split, game_moves,  # noqa: E402
                            game_tensors, move_planes, player_games, rank_of_handle, store_game)
from go_stage2.episodes import embed_games, prototype, score_episode, similarity_matrix  # noqa: E402
from go_stage2.model import DEFAULT as MODEL_DEFAULT  # noqa: E402
from go_stage2.model import GE2ELoss, PlayerStyleModel, auxiliary_losses  # noqa: E402
from go_stage2.train import TRAIN_DEFAULT, lr_at  # noqa: E402

EXTRA_DEFAULT = {"aam_weight": 0.0, "aam_scale": 30.0, "aam_margin": 0.1, "aam_ramp_epochs": 5.0,
                 "open_prob": 0.0, "init_from": "", "init_sha256": "", "data_seed": -1,
                 "few_support": 10}
FEW_LAYOUT = ((1, 1), (1, 1), (1, 1), (1, 1), (2, 2), (2, 2), (3, 3), (5, 5))  # (k, games) per query
EXT_DEFAULT = {"ext_store": "", "ext_frac": 0.0, "ext_loss": "separate"}
EXT_LOSSES = ("separate", "joint")


def ext_players_per_batch(ext, n_players):
    """Validate the --ext-* options; return the number of external players per batch (0 = off)."""
    frac, store, mode = float(ext["ext_frac"]), str(ext["ext_store"] or ""), ext["ext_loss"]
    if mode not in EXT_LOSSES:
        raise ValueError(f"ext_loss must be one of {EXT_LOSSES}")
    if frac == 0:
        if store or mode != EXT_DEFAULT["ext_loss"]:
            raise ValueError("--ext-store/--ext-loss need --ext-frac > 0")
        return 0
    if not store:
        raise ValueError("--ext-frac needs --ext-store")
    if not 0 < frac <= 1:
        raise ValueError("ext_frac must be in (0, 1]")
    n_ext = int(round(frac * n_players))
    if n_ext < 2 or n_players - n_ext == 1:
        raise ValueError(f"ext_frac {frac} gives {n_ext} external / {n_players - n_ext} competition players; "
                         "each non-empty group needs >= 2")
    return n_ext


def mixed_ge2e(criterion, emb, n_comp, n_ext, m_games, mode):
    """GE2E on a batch whose first n_comp players are competition players, the rest external.

    Returns (loss, accuracy, extra scalars for logging)."""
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


def crop_tensors(point, black, start, end, target_black, *, max_moves, rng, symmetry, open_prob):
    """game_tensors with an opening-biased crop offset."""
    times, points = game_moves(point, black, start, target_black)
    if len(times) > max_moves:
        if rng.random() < open_prob:
            offset = 0
        else:
            offset = int(rng.integers(len(times) - max_moves + 1))
        times, points = times[offset:offset + max_moves], points[offset:offset + max_moves]
    planes = move_planes(point, black, start, end, target_black, times, symmetry)
    return planes, SYMMETRY[symmetry][points].astype(np.int64), times.astype(np.int64)


class ArrayStore:
    """The interval arrays of one store split, memory-mapped (all ``store_game`` needs).

    Used by loader workers for the external store, whose games.json (millions of handles) would
    otherwise be parsed by every worker of every epoch."""

    def __init__(self, directory):
        directory = Path(directory)
        load = lambda name: np.load(directory / f"{name}.npy", mmap_mode="r")  # noqa: E731
        self.point, self.black, self.start, self.end = (load(k) for k in ("point", "black", "start", "end"))
        self.stone_offsets, self.target_black = load("stone_offsets"), load("target_black")
        if len(self.stone_offsets) != len(self.target_black) + 1:
            raise ValueError(f"inconsistent store: {directory}")


class Batches(IterableDataset):
    """GE2E batches (n players x m games x k moves) that also carry a global class id."""

    def __init__(self, store_dir, train_players, *, n_players, m_games, k_moves, steps, seed,
                 symmetry_augment, open_prob, ext_store=None, n_ext=0):
        _, store = open_store(store_dir, "train")
        games = player_games(store)
        self.players = np.array([p for p in train_players if len(games[p]) >= m_games], dtype=np.int64)
        if len(self.players) < n_players - n_ext:
            raise ValueError("not enough training players with m_games games")
        self.class_of = np.full(len(store.players), -1, dtype=np.int64)
        self.class_of[self.players] = np.arange(len(self.players))
        self.games = games
        self.ranks = np.array([rank_of_handle(h) for h in store.handles], dtype=np.int64)
        self.store_dir, self.n, self.m, self.k = str(store_dir), n_players, m_games, k_moves
        self.steps, self.seed, self.symmetry_augment, self.open_prob = steps, seed, symmetry_augment, open_prob
        self.epoch = 0
        self._store = None
        # external players (never dev): every player of the external store with >= m_games entries
        self.n_ext, self.n_comp = n_ext, n_players - n_ext
        self.ext_dir, self._ext_store = (str(ext_store) if n_ext else None), None
        if n_ext:
            _, ext = open_store(ext_store, "train")
            ext_games = player_games(ext)
            self.ext_players = np.array([p for p in range(len(ext.players)) if len(ext_games[p]) >= m_games],
                                        dtype=np.int64)
            if len(self.ext_players) < n_ext:
                raise ValueError("not enough external players with m_games games")
            self.ext_games = ext_games
            del ext

    def _tensors(self, record, rng, sym):
        if self.open_prob > 0:
            return crop_tensors(*record, max_moves=self.k, rng=rng, symmetry=sym, open_prob=self.open_prob)
        return game_tensors(*record, max_moves=self.k, rng=rng, symmetry=sym)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nworkers = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(self.seed + 1000 * self.epoch + wid)
        if self._store is None:
            self._store = open_store(self.store_dir, "train")[1]
        if self.n_ext and self._ext_store is None:
            self._ext_store = ArrayStore(Path(self.ext_dir) / "train")
        for _ in range(self.steps // nworkers):
            chosen = rng.choice(self.players, self.n_comp, replace=False)
            items, labels, ranks, classes = [], [], [], []
            for local, p in enumerate(chosen):
                for g in rng.choice(self.games[p], self.m, replace=False):
                    sym = int(rng.integers(8)) if self.symmetry_augment else 0
                    record = store_game(self._store, int(g))
                    if self.open_prob > 0:
                        items.append(crop_tensors(*record, max_moves=self.k, rng=rng, symmetry=sym,
                                                  open_prob=self.open_prob))
                    else:
                        items.append(game_tensors(*record, max_moves=self.k, rng=rng, symmetry=sym))
                    labels.append(local)
                    ranks.append(self.ranks[int(g)])
                    classes.append(self.class_of[p])
            if self.n_ext:  # external players follow the competition players: labels n_comp..n-1
                for local, p in enumerate(rng.choice(self.ext_players, self.n_ext, replace=False), self.n_comp):
                    for g in rng.choice(self.ext_games[p], self.m, replace=False):
                        sym = int(rng.integers(8)) if self.symmetry_augment else 0
                        items.append(self._tensors(store_game(self._ext_store, int(g)), rng, sym))
                        labels.append(local)
                        ranks.append(-1)
                        classes.append(-1)
            batch = collate_games(items)
            batch["player"] = torch.tensor(labels)
            batch["rank"] = torch.tensor(np.array(ranks))
            batch["cls"] = torch.tensor(np.array(classes))
            yield batch


class AAMHead(nn.Module):
    """Additive angular margin softmax (ArcFace) on unit-norm embeddings."""

    def __init__(self, n_classes, dim, scale):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.scale = float(scale)

    def forward(self, emb, labels, margin):
        cos = F.normalize(emb, dim=-1) @ F.normalize(self.weight, dim=-1).t()
        cos = cos.clamp(-1 + 1e-6, 1 - 1e-6)
        logits = cos
        if margin > 0:
            target = cos.gather(1, labels[:, None])
            theta = torch.acos(target)
            with_margin = torch.where(theta + margin < math.pi, torch.cos(theta + margin),
                                      target - margin * math.sin(margin))
            logits = cos.scatter(1, labels[:, None], with_margin)
        loss = F.cross_entropy(self.scale * logits, labels)
        accuracy = (cos.argmax(1) == labels).float().mean()
        return loss, accuracy


def few_episode(store, dev_players, *, seed, support_games):
    """Few-game dev episode: per dev player ``support_games`` support games and eight queries."""
    games = player_games(store)
    rng = np.random.default_rng(seed + 7)
    need = support_games + sum(n for _k, n in FEW_LAYOUT)
    support, queries = {}, []
    for p in dev_players:
        g = rng.permutation(games[p])
        if len(g) < need:
            raise ValueError("dev player lacks games for the few-game dev episode")
        support[p] = g[:support_games].tolist()
        offset = support_games
        for k, n in FEW_LAYOUT:
            queries.append((p, k, g[offset:offset + n].tolist()))
            offset += n
    return support, queries


def official(rank0):
    return math.exp(-rank0) if rank0 < 5 else 0.0


def evaluate_dev(model, store_dir, support, queries, f_support, f_queries, device, *, max_moves, num_workers):
    """Both dev episodes from one embedding pass (cosine ranking, support games only)."""
    indices = sorted({g for gs in support.values() for g in gs} | {g for _, gs in queries for g in gs} |
                     {g for gs in f_support.values() for g in gs} | {g for _, _, gs in f_queries for g in gs})
    emb = embed_games(model, store_dir, "train", indices, device, max_moves=max_moves, num_workers=num_workers)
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


@torch.no_grad()
def init_class_weights(model, head, dataset, store_dir, device, *, k_moves, seed, games_per_class=8):
    """Start the AAM class weights at each training player's mean crop embedding."""
    store = open_store(store_dir, "train")[1]
    rng = np.random.default_rng(seed + 99)
    model.eval()
    sums = torch.zeros(len(dataset.players), head.weight.shape[1], device=device)
    items, classes = [], []

    def flush():
        if not items:
            return
        batch = collate_games(items)
        planes, points, times, mask = (batch[k].to(device) for k in ("planes", "points", "times", "mask"))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            emb = model(planes, points, times, mask)[0]
        sums.index_add_(0, torch.tensor(classes, device=device), F.normalize(emb.float(), dim=-1))
        items.clear()
        classes.clear()

    for ci, p in enumerate(dataset.players):
        for g in rng.choice(dataset.games[p], min(games_per_class, len(dataset.games[p])), replace=False):
            items.append(game_tensors(*store_game(store, int(g)), max_moves=k_moves, rng=rng,
                                      symmetry=int(rng.integers(8)) if dataset.symmetry_augment else 0))
            classes.append(ci)
        if len(items) >= 256:
            flush()
    flush()
    head.weight.copy_(F.normalize(sums, dim=-1))


def train(store_dir, run_dir, *, device=None, **overrides):
    ext = {k: overrides.pop(k, v) for k, v in EXT_DEFAULT.items()}
    unknown = set(overrides) - set(TRAIN_DEFAULT) - set(MODEL_DEFAULT) - set(EXTRA_DEFAULT)
    if unknown:
        raise ValueError(f"unknown options: {sorted(unknown)}")
    config = TRAIN_DEFAULT | MODEL_DEFAULT | EXTRA_DEFAULT | overrides
    if config["data_seed"] < 0:
        config["data_seed"] = config["seed"]
    n_ext = ext_players_per_batch(ext, config["n_players"])
    n_comp = config["n_players"] - n_ext
    ext_dir = None
    if n_ext:  # recorded only when used, so plain runs keep train2's exact config
        ext_dir = Path(ext["ext_store"]).absolute()
        config |= {"ext_store": str(ext_dir), "ext_frac": float(ext["ext_frac"]), "ext_loss": ext["ext_loss"]}
    run_dir, store_dir = Path(run_dir), Path(store_dir)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state_path = run_dir / "last.pt"
    resume = state_path.exists()
    if resume:
        saved = json.loads((run_dir / "config.json").read_text())
        if saved["config"] != config:
            raise ValueError("resume requested with a different configuration")
        if n_ext and saved.get("ext_store_meta_sha256") != sha256_file(ext_dir / "meta.json"):
            raise ValueError("resume requested with a different external store")
    else:
        run_dir.mkdir(parents=True)  # refuses to reuse an existing run without last.pt
        meta, _ = open_store(store_dir, "train")
        record = {
            "config": config, "device": str(device), "torch": torch.__version__,
            "store": str(store_dir.absolute()), "store_meta_sha256": sha256_file(store_dir / "meta.json"),
            "store_train_players": meta["train_players_kept"], "store_train_games": meta["train_games"],
            "script": str(Path(__file__).resolve()), "script_sha256": sha256_file(Path(__file__).resolve()),
        }
        if n_ext:
            ext_meta = json.loads((ext_dir / "meta.json").read_text())
            record |= {"ext_store_meta_sha256": sha256_file(ext_dir / "meta.json"),
                       "ext_store_players": ext_meta["train_players_kept"],
                       "ext_store_entries": ext_meta["train_games"],
                       "ext_players_per_batch": n_ext, "comp_players_per_batch": n_comp}
        (run_dir / "config.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")

    seed_everything(config["seed"])
    _, store = open_store(store_dir, "train")
    train_players, dev_players = dev_split(store, seed=config["seed"], n_dev=config["dev_players"],
                                           min_games=config["dev_min_games"])
    support, queries = dev_episode(store, dev_players, seed=config["seed"],
                                   support_games=config["dev_support"], query_games=config["dev_query"])
    f_support, f_queries = few_episode(store, dev_players, seed=config["seed"],
                                       support_games=config["few_support"])
    dataset = Batches(store_dir, train_players, n_players=config["n_players"], m_games=config["m_games"],
                      k_moves=config["k_moves"], steps=config["steps_per_epoch"], seed=config["data_seed"],
                      symmetry_augment=config["symmetry_augment"], open_prob=config["open_prob"],
                      ext_store=ext_dir, n_ext=n_ext)
    workers = config["num_workers"]
    if config["steps_per_epoch"] % max(workers, 1):
        raise ValueError("steps_per_epoch must be divisible by num_workers")
    loader = DataLoader(dataset, batch_size=None, num_workers=workers, pin_memory=device.type == "cuda",
                        multiprocessing_context="fork" if workers else None,
                        prefetch_factor=4 if workers else None)
    model = PlayerStyleModel(**{k: config[k] for k in MODEL_DEFAULT}).to(device)
    criterion = GE2ELoss().to(device)
    head = (AAMHead(len(dataset.players), config["embed_dim"], config["aam_scale"]).to(device)
            if config["aam_weight"] > 0 else None)
    if not resume and config["init_from"]:
        init = Path(config["init_from"])
        if sha256_file(init) != config["init_sha256"]:
            raise ValueError("init checkpoint sha256 mismatch")
        model.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
        prior = init.parent / "last.pt"
        if prior.exists():  # learned GE2E scale/bias of the source run
            criterion.load_state_dict(torch.load(prior, map_location="cpu", weights_only=False)["criterion"])
        if head is not None:
            init_class_weights(model, head, dataset, store_dir, device, k_moves=config["k_moves"],
                               seed=config["data_seed"])
    params = list(model.parameters()) + list(criterion.parameters())
    if head is not None:
        params += list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    total_steps = config["epochs"] * config["steps_per_epoch"]
    ramp_steps = max(1.0, config["aam_ramp_epochs"] * config["steps_per_epoch"])
    history, best, best_few, start_epoch = [], -1.0, -1.0, 0
    if resume:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        criterion.load_state_dict(state["criterion"])
        if head is not None:
            head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        history, best, best_few, start_epoch = state["history"], state["best"], state["best_few"], state["epoch"]
        print(f"resumed after epoch {start_epoch} (best dev {best:.4f}, few {best_few:.4f})", flush=True)

    summary = {"train_players": len(dataset.players), "dev_players": len(dev_players),
               "parameters": sum(p.numel() for p in model.parameters()),
               "aam_classes": len(dataset.players) if head is not None else 0}
    if n_ext:
        summary |= {"ext_players": len(dataset.ext_players), "ext_per_batch": n_ext, "comp_per_batch": n_comp,
                    "ext_loss": config["ext_loss"]}
    print(json.dumps(summary), flush=True)
    ext_keys = (() if not n_ext else ("ge2e_comp", "ge2e_ext", "acc_comp", "acc_ext")
                if config["ext_loss"] == "separate" else ("acc_comp", "acc_ext"))
    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        dataset.epoch = epoch
        t0 = time.time()
        sums = {"loss": 0.0, "ge2e": 0.0, "policy": 0.0, "rank": 0.0, "acc": 0.0, "aam": 0.0, "aam_acc": 0.0}
        sums |= {k: 0.0 for k in ext_keys}
        steps = 0
        for batch in loader:
            step = epoch * config["steps_per_epoch"] + steps
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, total_steps, config["learning_rate"], config["warmup_steps"])
            planes, points, times, mask, ranks, cls = (batch[k].to(device, non_blocking=True)
                                                       for k in ("planes", "points", "times", "mask", "rank", "cls"))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                emb, policy, rank_logits = model(planes, points, times, mask)
            emb = emb.float()
            extra = {}
            if n_ext:
                ge2e, acc, extra = mixed_ge2e(criterion, emb, n_comp, n_ext, config["m_games"], config["ext_loss"])
            else:
                ge2e, acc = criterion(emb.view(config["n_players"], config["m_games"], -1))
            # external rows carry rank -1: auxiliary_losses' rank term skips them, the policy term keeps them
            policy_loss, rank_loss = auxiliary_losses(policy.float(), points, mask, rank_logits.float(), ranks)
            loss = ge2e + config["policy_weight"] * policy_loss + config["rank_weight"] * rank_loss
            aam_value = aam_acc = 0.0
            if head is not None:
                margin = config["aam_margin"] * min(1.0, step / ramp_steps)
                if n_ext:
                    comp_rows = cls >= 0
                    aam_loss, aam_accuracy = head(emb[comp_rows], cls[comp_rows], margin)
                else:
                    aam_loss, aam_accuracy = head(emb, cls, margin)
                loss = loss + config["aam_weight"] * aam_loss
                aam_value, aam_acc = aam_loss.item(), aam_accuracy.item()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, config["grad_clip"])
            optimizer.step()
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"non-finite loss at epoch {epoch + 1} step {steps + 1}")
            for key, v in (("loss", value), ("ge2e", ge2e.item()), ("policy", policy_loss.item()),
                           ("rank", rank_loss.item()), ("acc", acc.item()), ("aam", aam_value),
                           ("aam_acc", aam_acc), *extra.items()):
                sums[key] += v
            steps += 1
            if steps % config["log_interval"] == 0:
                print(f"  ep{epoch + 1} step {steps:,} " +
                      " ".join(f"{k} {v / steps:.4f}" for k, v in sums.items()) +
                      f" w {criterion.w.item():.2f} b {criterion.b.item():.2f} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
            if steps >= config["steps_per_epoch"]:
                break
        if steps != config["steps_per_epoch"]:
            raise RuntimeError(f"epoch {epoch + 1} produced {steps} steps")
        dev, few = evaluate_dev(model, store_dir, support, queries, f_support, f_queries, device,
                                max_moves=config["eval_max_moves"], num_workers=workers)
        record = {"epoch": epoch + 1, "minutes": (time.time() - t0) / 60,
                  **{k: v / steps for k, v in sums.items()},
                  "dev_official": dev["official_exponential_top5"], "dev_top1": dev["top1_accuracy"],
                  "dev_top5": dev["top5_recall"], "dev_mrr": dev["mrr_at_5"],
                  "few_mean": few["mean"], **{f"few_{k}": v for k, v in few.items() if k != "mean"}}
        history.append(record)
        print(f"Epoch {epoch + 1}/{config['epochs']} " + json.dumps(record), flush=True)
        torch.save(model.state_dict(), run_dir / f"epoch_{epoch + 1}.pt")
        if dev["official_exponential_top5"] > best:
            best = dev["official_exponential_top5"]
            torch.save(model.state_dict(), run_dir / "best_model.pt")
        if few["mean"] > best_few:
            best_few = few["mean"]
            torch.save(model.state_dict(), run_dir / "best_few.pt")
        torch.save({"model": model.state_dict(), "criterion": criterion.state_dict(),
                    "head": head.state_dict() if head is not None else None,
                    "optimizer": optimizer.state_dict(), "history": history, "best": best,
                    "best_few": best_few, "epoch": epoch + 1}, run_dir / "last.pt.partial")
        os.replace(run_dir / "last.pt.partial", state_path)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    complete = {"best_dev_official": best,
                "best_epoch": max(history, key=lambda h: h["dev_official"])["epoch"],
                "best_few_dev": best_few,
                "best_few_epoch": max(history, key=lambda h: h["few_mean"])["epoch"],
                "dev_players": len(dev_players), "dev_support": config["dev_support"],
                "dev_query": config["dev_query"],
                "checkpoint_sha256": {p.name: sha256_file(p) for p in sorted(run_dir.glob("*.pt"))
                                      if p.name != "last.pt"}}
    partial = run_dir / "complete.json.partial"
    partial.write_text(json.dumps(complete, sort_keys=True, indent=2) + "\n")
    os.replace(partial, run_dir / "complete.json")
    return complete


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--device")
    for name, value in (TRAIN_DEFAULT | MODEL_DEFAULT | EXTRA_DEFAULT).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=value)
        else:
            ap.add_argument(flag, type=type(value), default=value)
    ap.add_argument("--ext-store", default=EXT_DEFAULT["ext_store"])
    ap.add_argument("--ext-frac", type=float, default=EXT_DEFAULT["ext_frac"])
    ap.add_argument("--ext-loss", choices=EXT_LOSSES, default=EXT_DEFAULT["ext_loss"])
    args = vars(ap.parse_args())
    store, run_dir, device = args.pop("store"), args.pop("run_dir"), args.pop("device")
    if device is None and not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    complete = train(store, run_dir, device=device, **args)
    print(json.dumps({k: v for k, v in complete.items() if k != "checkpoint_sha256"}), flush=True)


if __name__ == "__main__":
    main()
