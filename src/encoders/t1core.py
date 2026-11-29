"""Shared Task-1 inference core (task1 agent, 2026-11-08).

Reuses the frozen 11/04 code read-only (``release-20261104/src``):
``go_stage1.features.replay``, ``go_stage2.data.game_tensors/collate_games``,
``go_stage2.train.build_model``. Nothing under ``release-20261104/`` or ``src/``
is modified.

Embedding engine
----------------
1. Replay every job once in a process pool (frozen ``replay``; optional
   setup-aware replay for root AB/AW stones).
2. Plan batches exactly like ``release_day_predict.bounded_embed_jobs``:
   chunks of ``chunk_games`` jobs in job order, consecutive usable games grouped
   by ``batch_games``, remainder flushed at the chunk end. With one model and
   symmetry 0 this reproduces the 11/04 embeddings bit for bit.
3. Worker processes build symmetry-0 planes (frozen ``game_tensors``); the GPU
   applies each dihedral symmetry as a permutation of the 361 board points and
   runs every model on it. A permutation on the GPU equals
   ``game_tensors(..., symmetry=s)`` on the CPU exactly (tested).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
REPO = CODE_DIR.parents[1]
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)

from go_stage1.features import replay, SIZE, HISTORY, OPEN_END  # noqa: E402
from go_stage2.data import SYMMETRY, NO_MOVE, collate_games, game_tensors, windows  # noqa: E402

SYMS_ALL = tuple(range(8))


# --------------------------------------------------------------------------- hashing
def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_digest(path) -> dict:
    path = Path(path)
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_digests() -> dict:
    """sha256 of this package's sources and the frozen modules it imports."""
    files = sorted(CODE_DIR.glob("*.py"))
    frozen = [
        REPO / "src/data/go_stage1/features.py", REPO / "src/encoders/go_stage2/data.py",
        REPO / "src/encoders/go_stage2/model.py", REPO / "src/encoders/go_stage2/train.py",
        REPO / "src/encoders/go_stage2/episodes.py", REPO / "src/data/go_stage0/submission.py",
    ]
    return {str(p): sha256_file(p) for p in files + frozen if p.exists()}


# --------------------------------------------------------------------------- models
def load_model(run_dir, checkpoint, expected_sha256, device):
    """Load one checkpoint; bind its bytes to the expected hash and the run record."""
    import torch
    from go_stage2.train import build_model

    run_dir = Path(run_dir)
    path = run_dir / checkpoint
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"{path}: sha256 {actual} != expected {expected_sha256}")
    complete = json.loads((run_dir / "complete.json").read_text())
    recorded = complete.get("checkpoint_sha256", {}).get(checkpoint)
    if recorded != actual:
        raise ValueError(f"{path}: sha256 not recorded in complete.json")
    config = json.loads((run_dir / "config.json").read_text())
    model = build_model(config["config"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model = model.eval().to(device)
    info = {"run_dir": str(run_dir), "checkpoint": checkpoint, "sha256": actual,
            "best_epoch": complete.get("best_epoch"),
            "best_dev_official": complete.get("best_dev_official"),
            "seed": config["config"].get("seed"),
            "symmetry_augment": config["config"].get("symmetry_augment")}
    return model, info


# --------------------------------------------------------------------------- symmetry
def symmetry_permutations():
    """(inverse point permutation (8,361), extended forward map (8,362) keeping NO_MOVE)."""
    inv = np.argsort(SYMMETRY.astype(np.int64), axis=1)
    ext = np.concatenate([SYMMETRY.astype(np.int64), np.full((8, 1), NO_MOVE, np.int64)], axis=1)
    return inv, ext


def permute_planes_numpy(planes, points, sym):
    """CPU reference of the GPU transform (used by tests)."""
    if sym == 0:
        return planes, points
    inv, ext = symmetry_permutations()
    shape = planes.shape
    flat = planes.reshape(*shape[:-2], SIZE * SIZE)[..., inv[sym]]
    return flat.reshape(shape), ext[sym][points]


class GpuSymmetry:
    def __init__(self, device):
        import torch
        inv, ext = symmetry_permutations()
        self.inv = torch.as_tensor(inv, device=device)
        self.ext = torch.as_tensor(ext, device=device)

    def apply(self, planes, points, sym):
        if sym == 0:
            return planes, points
        b, k, c, h, w = planes.shape
        flat = planes.reshape(b, k, c, h * w).index_select(3, self.inv[sym])
        return flat.reshape(b, k, c, h, w), self.ext[sym][points]


# --------------------------------------------------------------------------- replay
SETUP_PROPS = ("AB", "AW", "AE")


def inspect_root(sgf_text):
    """Parse once; return root facts used by schema discovery and the setup policy."""
    from sgfmill import sgf

    game = sgf.Sgf_game.from_string(sgf_text)
    root = game.get_root()
    facts = {"size": game.get_size(), "hd": None, "ha": None, "km": None,
             "root_setup": {}, "nonroot_setup": 0, "moves": 0, "passes": 0,
             "first_mover": None}
    for prop in ("HD", "HA", "KM"):
        if root.has_property(prop):
            raw = root.get_raw(prop).decode("utf-8", "replace").strip()
            facts[prop.lower()] = raw
    for prop in SETUP_PROPS:
        if root.has_property(prop):
            facts["root_setup"][prop] = len(root.get(prop))
    for node in game.get_main_sequence()[1:]:
        if any(node.has_property(p) for p in SETUP_PROPS):
            facts["nonroot_setup"] += 1
        color, move = node.get_move()
        if color is None:
            continue
        if facts["first_mover"] is None:
            facts["first_mover"] = color
        if move is None:
            facts["passes"] += 1
        else:
            facts["moves"] += 1
    return facts


def replay_with_setup(sgf_content, target_color):
    """Frozen ``replay`` plus root AB/AW stones placed before move 1 (start=0).

    Stones are taken only from AB/AW; HD is never mapped to placements. Setup
    stones are never treated as moves (``game_moves_setup`` drops start==0).
    """
    from sgfmill import boards, sgf
    from go_stage1.features import GameRecord

    target = target_color.lower()
    if target not in ("b", "w"):
        raise ValueError(f"invalid target colour {target_color!r}")
    game = sgf.Sgf_game.from_string(sgf_content)
    board = boards.Board(SIZE)
    root = game.get_root()
    blacks = list(root.get("AB")) if root.has_property("AB") else []
    whites = list(root.get("AW")) if root.has_property("AW") else []
    if root.has_property("AE") and root.get("AE"):
        raise ValueError("AE setup is not supported")
    board.apply_setup(blacks, whites, [])
    live, stones, targets = {}, [], []
    for point in blacks:
        live[tuple(point)] = ("b", 0)
    for point in whites:
        live[tuple(point)] = ("w", 0)
    t = 0
    for node in game.get_main_sequence()[1:]:
        if any(node.has_property(p) for p in SETUP_PROPS):
            raise ValueError("non-root setup is not supported")
        color, move = node.get_move()
        if move is None:
            continue
        if color == target and t >= HISTORY - 1:
            targets.append(t)
        row, col = move
        nearby = [(r, c) for r, c in ((row, col), (row - 1, col), (row + 1, col),
                                      (row, col - 1), (row, col + 1))
                  if 0 <= r < SIZE and 0 <= c < SIZE]
        before = [board.get(r, c) for r, c in nearby]
        board.play(row, col, color)
        live[(row, col)] = (color, t + 1)
        if any((was is not None or point == (row, col)) and board.get(*point) is None
               for point, was in zip(nearby, before)):
            for point in [p for p in live if board.get(*p) is None]:
                stone_color, began = live.pop(point)
                if began < t + 1:
                    stones.append((point, stone_color, began, t + 1))
        t += 1
        if t >= OPEN_END:
            raise ValueError("game too long for int16 snapshot indices")
    stones.extend((point, c, began, OPEN_END) for point, (c, began) in live.items())
    return GameRecord(
        point=np.array([r * SIZE + c for (r, c), *_ in stones], dtype=np.uint16),
        black=np.array([c == "b" for _, c, _, _ in stones], dtype=bool),
        start=np.array([s for *_, s, _ in stones], dtype=np.int16),
        end=np.array([e for *_, e in stones], dtype=np.int16),
        targets=np.array(targets, dtype=np.int16),
        target_black=target == "b",
    )


def game_tensors_setup(point, black, start, end, target_black, *, max_moves, symmetry=0):
    """``game_tensors`` for records with setup stones (start==0 are not moves)."""
    own = (np.asarray(black, dtype=bool) == bool(target_black)) & (np.asarray(start) >= 1)
    times = np.asarray(start, dtype=np.int32)[own] - 1
    order = np.argsort(times, kind="stable")
    times, points = times[order], np.asarray(point, dtype=np.int32)[own][order]
    if len(times) > max_moves:
        times, points = times[:max_moves], points[:max_moves]
    pts = SYMMETRY[symmetry][np.asarray(point, dtype=np.int64)]
    planes = windows(pts, black, start, end, times, target_black)
    return planes, SYMMETRY[symmetry][points].astype(np.int64), times.astype(np.int64)


def replay_job(job):
    """job = (key, sgf, color, mode) -> (key, record tuple | None, error | None, has_setup).

    mode 'legacy' = frozen replay (root setup ignored, exactly as 11/04);
    mode 'setup'  = root AB/AW stones placed.
    """
    key, content, color, mode = job
    try:
        if mode == "setup":
            r = replay_with_setup(content, color)
            has_setup = bool(np.any(np.asarray(r.start) == 0))
        else:
            r = replay(content, color)
            has_setup = False
    except Exception as exc:  # noqa: BLE001 - counted like the tutorial skip
        return key, None, type(exc).__name__, False
    return key, (r.point, r.black, r.start, r.end, r.target_black), None, has_setup


def n_target_moves(record, has_setup):
    point, black, start, end, target_black = record
    own = np.asarray(black, dtype=bool) == bool(target_black)
    if has_setup:
        own &= np.asarray(start) >= 1
    return int(own.sum())


def replay_all(jobs, workers, *, chunksize=64):
    """Replay jobs in order; returns list aligned with jobs."""
    if workers > 1:
        with get_context("spawn").Pool(workers) as pool:
            return pool.map(replay_job, jobs, chunksize=max(1, chunksize))
    return [replay_job(job) for job in jobs]


def plan_batches(replayed, *, chunk_games=128, batch_games=32):
    """Legacy batch boundaries; returns (list of index lists, skipped Counter)."""
    batches, skipped = [], Counter()
    for origin in range(0, len(replayed), chunk_games):
        current = []
        for i in range(origin, min(origin + chunk_games, len(replayed))):
            key, record, error, has_setup = replayed[i]
            if record is None:
                skipped[error or "error"] += 1
                continue
            if n_target_moves(record, has_setup) == 0:
                skipped["no_target_moves"] += 1
                continue
            current.append(i)
            if len(current) >= batch_games:
                batches.append(current)
                current = []
        if current:
            batches.append(current)
    return batches, skipped


def plan_batches_sorted(replayed, *, batch_games=64, max_moves=256):
    """Usable games ordered by (capped) move count, grouped by ``batch_games`` (less padding)."""
    skipped = Counter()
    keyed = []
    for i, (_key, record, error, has_setup) in enumerate(replayed):
        if record is None:
            skipped[error or "error"] += 1
            continue
        n = n_target_moves(record, has_setup)
        if n == 0:
            skipped["no_target_moves"] += 1
            continue
        keyed.append((min(n, max_moves), i))
    keyed.sort()
    order = [i for _n, i in keyed]
    return [order[j:j + batch_games] for j in range(0, len(order), batch_games)], skipped


class _BatchDataset:
    """Map-style dataset: batch index -> collated symmetry-0 tensors."""

    def __init__(self, replayed, batches, max_moves):
        self.replayed, self.batches, self.max_moves = replayed, batches, max_moves

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, j):
        items = []
        for i in self.batches[j]:
            _key, record, _err, has_setup = self.replayed[i]
            if has_setup:
                items.append(game_tensors_setup(*record, max_moves=self.max_moves))
            else:
                items.append(game_tensors(*record, max_moves=self.max_moves))
        batch = collate_games(items)
        batch["index"] = np.asarray(self.batches[j], dtype=np.int64)
        return batch


def _identity(x):
    return x


def embed_replayed(replayed, models, device, *, syms=(0,), max_moves=256, batch_games=32,
                   chunk_games=128, loader_workers=8, progress_label="embed", progress_every=5000,
                   log=print, length_sorted=False, model_syms=None):
    """Embed replayed jobs with every model under every symmetry.

    ``model_syms`` (optional) maps a model name to the subset of ``syms`` it runs
    (e.g. ``{"E3b": (0,)}``); models not listed run every symmetry. Without it the
    loop is exactly the original one.

    Returns (out, skipped, stats). ``out[name]`` = {"sym0": (N,E) or None,
    "tta": (N,E) normalised mean over ``syms`` or None, "valid": bool (N,)} aligned
    with ``replayed``. Rows of skipped games stay zero with valid=False.
    """
    import torch
    from torch.utils.data import DataLoader

    if length_sorted:
        batches, skipped = plan_batches_sorted(replayed, batch_games=batch_games, max_moves=max_moves)
    else:
        batches, skipped = plan_batches(replayed, chunk_games=chunk_games, batch_games=batch_games)
    n = len(replayed)
    embed_dim = None
    names = [name for name, _ in models]
    out = {name: {"sym0": None, "tta": None, "valid": np.zeros(n, dtype=bool)} for name in names}
    gsym = GpuSymmetry(device) if device.type == "cuda" else None
    dataset = _BatchDataset(replayed, batches, max_moves)
    loader = DataLoader(dataset, batch_size=None, shuffle=False, num_workers=loader_workers,
                        collate_fn=_identity, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if loader_workers else None,
                        multiprocessing_context="fork" if loader_workers else None)
    t0 = time.time()
    done = 0
    last_report = 0
    gpu_seconds = 0.0
    with torch.no_grad():
        for batch in loader:
            index = batch.pop("index")
            index = index.numpy() if hasattr(index, "numpy") else np.asarray(index)
            t_gpu = time.time()
            planes, points, times, mask = (batch[k].to(device, non_blocking=True)
                                           for k in ("planes", "points", "times", "mask"))
            acc = {}
            for s in syms:
                if model_syms and not any(s in model_syms.get(nm, syms) for nm, _m in models):
                    continue
                if gsym is not None:
                    p_s, pt_s = gsym.apply(planes, points, s)
                else:
                    p_np, pt_np = permute_planes_numpy(planes.numpy(), points.numpy(), s)
                    p_s, pt_s = torch.from_numpy(np.ascontiguousarray(p_np)), torch.from_numpy(pt_np)
                for name, model in models:
                    if model_syms and s not in model_syms.get(name, syms):
                        continue
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        emb = model(p_s, pt_s, times, mask)[0]
                    emb = emb.float().cpu().numpy()
                    if embed_dim is None:
                        embed_dim = emb.shape[1]
                        for nm in names:
                            out[nm]["sym0"] = np.zeros((n, embed_dim), np.float32) if 0 in syms else None
                            out[nm]["tta"] = np.zeros((n, embed_dim), np.float32)
                    if s == 0 and out[name]["sym0"] is not None:
                        out[name]["sym0"][index] = emb
                    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
                    acc[name] = acc.get(name, 0) + unit.astype(np.float64)
            for name in names:
                mean = acc[name]
                out[name]["tta"][index] = (mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True),
                                                             1e-12)).astype(np.float32)
                out[name]["valid"][index] = True
            gpu_seconds += time.time() - t_gpu
            done += len(index)
            if progress_every and done - last_report >= progress_every:
                last_report = done
                rate = done / max(time.time() - t0, 1e-9)
                log(f"[{progress_label}] {done}/{n} games, {rate:.1f} games/s", flush=True)
    stats = {"games": n, "embedded": int(done), "batches": len(batches),
             "skipped": {str(k): int(v) for k, v in sorted(skipped.items())},
             "embed_seconds": time.time() - t0, "gpu_loop_seconds": gpu_seconds,
             "syms": list(syms), "models": names, "max_moves": max_moves,
             "batch_games": batch_games, "chunk_games": chunk_games, "length_sorted": bool(length_sorted),
             "model_syms": {k: list(v) for k, v in (model_syms or {}).items()}}
    return out, skipped, stats


def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def env_info():
    import platform
    try:
        import torch
        torch_version = torch.__version__
    except Exception:  # noqa: BLE001
        torch_version = None
    return {"host": platform.node(), "python": sys.version.split()[0], "torch": torch_version,
            "gpu": gpu_name(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_job_name": os.environ.get("SLURM_JOB_NAME")}
