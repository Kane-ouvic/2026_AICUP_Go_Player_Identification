"""Tutorial triplet-loss training on meta-train identities only.

Mirrors ``player-identification.ipynb`` sections 2-3 (commit 359e06f): sample two
players uniformly, two distinct games of the positive player and one game of the
negative, then one uniformly random window per game; seed each DataLoader
worker with ``seed + 1000 * epoch + worker_id``; AdamW, TripletMarginLoss
(p=2), bf16 autocast on CUDA, a single concatenated forward pass; save every
epoch and keep ``best_model.pt`` by lowest mean training loss (no validation
data enters checkpoint selection).
"""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from .network import GoPlayerResNet
from .store import open_store, sha256_file

TUTORIAL = {"epochs": 5, "steps_per_epoch": 15_000, "batch_size": 100, "learning_rate": 1e-4,
            "margin": 0.5, "seed": 42, "num_workers": 8, "channels": 128, "blocks": 16,
            "embed_dim": 256}


class TripletDataset(IterableDataset):
    def __init__(self, store_dir, steps_per_epoch, batch_size, seed):
        _, store = open_store(store_dir, "train")
        if store.players is None:
            raise ValueError("training store has no meta-train labels")
        order = np.argsort(np.asarray(store.game_player), kind="stable")
        bounds = np.searchsorted(np.asarray(store.game_player)[order], np.arange(len(store.players) + 1))
        self.games = [order[bounds[i]:bounds[i + 1]] for i in range(len(store.players))]
        if any(len(g) < 2 for g in self.games) or len(self.games) < 2:
            raise ValueError("every training player needs two usable games")
        self.store_dir, self.samples, self.seed = str(store_dir), steps_per_epoch * batch_size, seed
        self.epoch = 0
        self._store = None  # opened lazily so workers do not pickle memory maps

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nworkers = (info.id, info.num_workers) if info else (0, 1)
        # The tutorial increments the epoch inside persistent workers; setting it
        # explicitly gives the same seeds without persistent-worker shutdown hangs.
        rng = np.random.default_rng(self.seed + 1000 * self.epoch + wid)
        if self._store is None:
            self._store = open_store(self.store_dir, "train")[1]
        for _ in range(self.samples // nworkers):
            pos, neg = rng.choice(len(self.games), 2, replace=False)
            anchor, positive = rng.choice(self.games[pos], 2, replace=False)
            negative = self.games[neg][rng.integers(len(self.games[neg]))]
            yield tuple(self._window(g, rng) for g in (anchor, positive, negative))

    def _window(self, game, rng):
        return self._store.windows(int(game), [rng.integers(self._store.n_windows(int(game)))])[0]


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_model(config):
    return GoPlayerResNet(num_channels=config["channels"], num_blocks=config["blocks"],
                          embed_dim=config["embed_dim"])


def train(store_dir, run_dir, *, device=None, log_interval=5_000, **overrides):
    unknown = set(overrides) - set(TUTORIAL)
    if unknown:
        raise ValueError(f"unknown training options: {sorted(unknown)}")
    config = TUTORIAL | overrides
    if config["steps_per_epoch"] % max(config["num_workers"], 1):
        # Each worker yields samples // num_workers triplets, as in the tutorial.
        raise ValueError("steps_per_epoch must be divisible by num_workers")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True)  # refuses to reuse an existing run
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    meta, _ = open_store(store_dir, "train")
    seed_everything(config["seed"])
    (run_dir / "config.json").write_text(json.dumps({
        "config": config, "device": str(device), "torch": torch.__version__,
        "store": str(Path(store_dir).absolute()),
        "store_meta_sha256": sha256_file(Path(store_dir) / "meta.json"),
        "store_train_players": meta["train_players_kept"], "store_train_games": meta["train_games"],
    }, sort_keys=True, indent=2) + "\n")

    dataset = TripletDataset(store_dir, config["steps_per_epoch"], config["batch_size"], config["seed"])
    workers = config["num_workers"]
    loader = DataLoader(dataset, batch_size=config["batch_size"], num_workers=workers,
                        pin_memory=device.type == "cuda", drop_last=True,
                        # The tutorial assumes Linux fork workers; spawn hangs at exit on macOS.
                        multiprocessing_context="fork" if workers else None)
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    criterion = torch.nn.TripletMarginLoss(margin=config["margin"], p=2, reduction="mean")
    history, best = [], float("inf")
    model.train()
    for epoch in range(config["epochs"]):
        t0, run_loss, steps = time.time(), 0.0, 0
        dataset.epoch = epoch
        for anchor, positive, negative in loader:
            n = anchor.size(0)
            x = torch.cat([anchor, positive, negative], 0).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                a, p, neg = model(x.float()).split(n)
                loss = criterion(a, p, neg)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            value = loss.item()
            if not np.isfinite(value):
                raise FloatingPointError(f"non-finite loss at epoch {epoch + 1} step {steps + 1}")
            run_loss += value
            steps += 1
            if steps % log_interval == 0:
                print(f"  ep{epoch + 1} step {steps:,} loss {run_loss / steps:.4f} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
            if steps >= config["steps_per_epoch"]:
                break
        if steps != config["steps_per_epoch"]:
            raise RuntimeError(f"epoch {epoch + 1} produced {steps} steps")
        average = run_loss / steps
        history.append({"epoch": epoch + 1, "loss": average, "minutes": (time.time() - t0) / 60})
        print(f"Epoch {epoch + 1}/{config['epochs']} loss {average:.4f}", flush=True)
        torch.save(model.state_dict(), run_dir / f"epoch_{epoch + 1}.pt")
        if average < best:
            best = average
            torch.save(model.state_dict(), run_dir / "best_model.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    complete = {"best_train_loss": best,
                "best_epoch": min(history, key=lambda h: h["loss"])["epoch"],
                "checkpoint_sha256": {p.name: sha256_file(p) for p in sorted(run_dir.glob("*.pt"))},
                "config_sha256": hashlib.sha256((run_dir / "config.json").read_bytes()).hexdigest()}
    partial = run_dir / "complete.json.partial"
    partial.write_text(json.dumps(complete, sort_keys=True, indent=2) + "\n")
    os.replace(partial, run_dir / "complete.json")
    return complete
