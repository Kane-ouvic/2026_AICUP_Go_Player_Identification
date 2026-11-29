"""GE2E training of the player-style model on meta-train identities.

A deterministic subset of prolific meta-train players is held out as a *dev*
episode for checkpoint selection (official exponential Top-5 under plain
cosine ranking). The frozen 400-way meta-val episodes are never read here.
Runs are resumable (``last.pt``) because the Nano-4 ``dev`` partition caps jobs
at four hours.
"""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from go_stage1.store import open_store, sha256_file
from go_stage1.train import seed_everything

from .data import GE2EBatches, dev_episode, dev_split
from .episodes import embed_games, score_episode
from .model import DEFAULT as MODEL_DEFAULT
from .model import GE2ELoss, PlayerStyleModel, auxiliary_losses

TRAIN_DEFAULT = {
    "epochs": 10, "steps_per_epoch": 2000, "n_players": 32, "m_games": 8, "k_moves": 32,
    "learning_rate": 3e-4, "weight_decay": 0.01, "warmup_steps": 500, "policy_weight": 0.3,
    "rank_weight": 0.1, "grad_clip": 1.0, "seed": 42, "num_workers": 8,
    "symmetry_augment": False, "dev_players": 300, "dev_min_games": 60, "dev_support": 40,
    "dev_query": 10, "eval_max_moves": 256, "log_interval": 100,
}


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def build_model(config):
    return PlayerStyleModel(**{k: config[k] for k in MODEL_DEFAULT})


def evaluate_dev(model, store_dir, support, queries, device, *, max_moves, num_workers):
    """Official-score the dev episode with cosine ranking (support games only)."""
    indices = sorted({g for gs in support.values() for g in gs} | {g for _, gs in queries for g in gs})
    emb = embed_games(model, store_dir, "train", indices, device, max_moves=max_moves,
                      num_workers=num_workers)
    row = {g: i for i, g in enumerate(indices)}
    names = sorted(support)
    support_vectors = {p: emb[[row[g] for g in support[p]]] for p in names}
    query_sets = [emb[[row[g] for g in gs]] for _, gs in queries]
    truths = [p for p, _ in queries]
    results, _ = score_episode(support_vectors, query_sets, truths, names, variants=("cosine",))
    return results["cosine"]


def train(store_dir, run_dir, *, device=None, resume=False, **overrides):
    unknown = set(overrides) - set(TRAIN_DEFAULT) - set(MODEL_DEFAULT)
    if unknown:
        raise ValueError(f"unknown training options: {sorted(unknown)}")
    config = TRAIN_DEFAULT | MODEL_DEFAULT | overrides
    run_dir, store_dir = Path(run_dir), Path(store_dir)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state_path = run_dir / "last.pt"
    if resume and state_path.exists():
        saved = json.loads((run_dir / "config.json").read_text())
        if saved["config"] != config:
            raise ValueError("resume requested with a different configuration")
    else:
        run_dir.mkdir(parents=True)  # refuses to reuse an existing run
        meta, _ = open_store(store_dir, "train")
        (run_dir / "config.json").write_text(json.dumps({
            "config": config, "device": str(device), "torch": torch.__version__,
            "store": str(store_dir.absolute()), "store_meta_sha256": sha256_file(store_dir / "meta.json"),
            "store_train_players": meta["train_players_kept"], "store_train_games": meta["train_games"],
        }, sort_keys=True, indent=2) + "\n")

    seed_everything(config["seed"])
    _, store = open_store(store_dir, "train")
    train_players, dev_players = dev_split(store, seed=config["seed"], n_dev=config["dev_players"],
                                           min_games=config["dev_min_games"])
    support, queries = dev_episode(store, dev_players, seed=config["seed"],
                                   support_games=config["dev_support"], query_games=config["dev_query"])
    dataset = GE2EBatches(store_dir, train_players, n_players=config["n_players"],
                          m_games=config["m_games"], k_moves=config["k_moves"],
                          steps=config["steps_per_epoch"], seed=config["seed"],
                          symmetry_augment=config["symmetry_augment"])
    if config["steps_per_epoch"] % max(config["num_workers"], 1):
        raise ValueError("steps_per_epoch must be divisible by num_workers")
    workers = config["num_workers"]
    loader = DataLoader(dataset, batch_size=None, num_workers=workers, pin_memory=device.type == "cuda",
                        multiprocessing_context="fork" if workers else None,
                        prefetch_factor=4 if workers else None)
    model = build_model(config).to(device)
    criterion = GE2ELoss().to(device)
    params = list(model.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    total_steps = config["epochs"] * config["steps_per_epoch"]
    history, best, start_epoch = [], -1.0, 0
    if resume and state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        criterion.load_state_dict(state["criterion"])
        optimizer.load_state_dict(state["optimizer"])
        history, best, start_epoch = state["history"], state["best"], state["epoch"]
        print(f"resumed after epoch {start_epoch} (best dev {best:.4f})", flush=True)

    print(json.dumps({"train_players": len(dataset.players), "dev_players": len(dev_players),
                      "parameters": sum(p.numel() for p in model.parameters())}), flush=True)
    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        dataset.epoch = epoch
        t0, sums, steps = time.time(), {"loss": 0.0, "ge2e": 0.0, "policy": 0.0, "rank": 0.0, "acc": 0.0}, 0
        for batch in loader:
            step = epoch * config["steps_per_epoch"] + steps
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, total_steps, config["learning_rate"], config["warmup_steps"])
            planes, points, times, mask, ranks = (batch[k].to(device, non_blocking=True)
                                                  for k in ("planes", "points", "times", "mask", "rank"))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                emb, policy, rank_logits = model(planes, points, times, mask)
            emb = emb.float().view(config["n_players"], config["m_games"], -1)
            ge2e, acc = criterion(emb)
            policy_loss, rank_loss = auxiliary_losses(policy.float(), points, mask, rank_logits.float(), ranks)
            loss = ge2e + config["policy_weight"] * policy_loss + config["rank_weight"] * rank_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, config["grad_clip"])
            optimizer.step()
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"non-finite loss at epoch {epoch + 1} step {steps + 1}")
            for key, v in (("loss", value), ("ge2e", ge2e.item()), ("policy", policy_loss.item()),
                           ("rank", rank_loss.item()), ("acc", acc.item())):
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
        dev = evaluate_dev(model, store_dir, support, queries, device,
                           max_moves=config["eval_max_moves"], num_workers=workers)
        record = {"epoch": epoch + 1, "minutes": (time.time() - t0) / 60,
                  **{k: v / steps for k, v in sums.items()},
                  "dev_official": dev["official_exponential_top5"], "dev_top1": dev["top1_accuracy"],
                  "dev_top5": dev["top5_recall"], "dev_mrr": dev["mrr_at_5"]}
        history.append(record)
        print(f"Epoch {epoch + 1}/{config['epochs']} " + json.dumps(record), flush=True)
        torch.save(model.state_dict(), run_dir / f"epoch_{epoch + 1}.pt")
        if dev["official_exponential_top5"] > best:
            best = dev["official_exponential_top5"]
            torch.save(model.state_dict(), run_dir / "best_model.pt")
        torch.save({"model": model.state_dict(), "criterion": criterion.state_dict(),
                    "optimizer": optimizer.state_dict(), "history": history, "best": best,
                    "epoch": epoch + 1}, run_dir / "last.pt.partial")
        os.replace(run_dir / "last.pt.partial", state_path)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    complete = {"best_dev_official": best,
                "best_epoch": max(history, key=lambda h: h["dev_official"])["epoch"],
                "dev_players": len(dev_players), "dev_support": config["dev_support"],
                "dev_query": config["dev_query"],
                "checkpoint_sha256": {p.name: sha256_file(p) for p in sorted(run_dir.glob("*.pt"))
                                      if p.name != "last.pt"}}
    partial = run_dir / "complete.json.partial"
    partial.write_text(json.dumps(complete, sort_keys=True, indent=2) + "\n")
    os.replace(partial, run_dir / "complete.json")
    return complete
