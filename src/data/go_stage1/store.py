"""Fail-closed binding of official CSVs, the frozen index and frozen episodes.

Two compact stores are written:

* ``train/``: every indexed ``split='train'`` game (meta-train identities only),
  with player labels for triplet sampling.
* ``eval/``: exactly the games referenced by the frozen 400-way manifests, keyed
  by ``file:ordinal`` handle. It holds no player labels; truth is read from the
  manifests only when scoring.

Meta-validation games outside the frozen manifests are never decoded.
"""

import csv
import hashlib
import json
import os
import sqlite3
from collections import Counter
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .features import replay, windows

FORMAT = "go-stage1-store-v1"
TUTORIAL_COMMIT = "359e06fcaf811f9e87179f12f71425dd18dbabd1"
MIN_GAMES = 2  # tutorial: a triplet needs two distinct games of one player
ARRAYS = ("point", "black", "start", "end", "targets")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_episode(episode):
    """Check one manifest's structure and support/query isolation."""
    candidates = episode["candidates"]
    if len(candidates) != episode["n_way"] or len(set(candidates)) != len(candidates):
        raise ValueError("manifest candidates are not n_way unique players")
    if set(episode["support"]) != set(candidates):
        raise ValueError("support keys differ from candidates")
    support = [h for p in candidates for h in episode["support"][p]]
    if any(len(episode["support"][p]) != episode["support_games"] for p in candidates):
        raise ValueError("support size differs from manifest support_games")
    query = [h for q in episode["questions"] for h in q["game_ids"]]
    if len(set(support)) != len(support) or len(set(query)) != len(query):
        raise ValueError("duplicate game handle inside support or queries")
    if set(support) & set(query):
        raise ValueError("support/query game overlap")
    for question in episode["questions"]:
        if question["player_id"] not in episode["support"]:
            raise ValueError("question truth is not a candidate")
        if len(question["game_ids"]) != episode["query_games"]:
            raise ValueError("question length differs from manifest query_games")


def load_frozen_episodes(manifest_dir, index_report, overlap_report):
    """Load manifests only if their bytes match the pinned Stage-0 report hashes."""
    report = json.loads(Path(index_report).read_text())
    if json.loads(Path(overlap_report).read_text()).get("leakage_gate_passed") is not True:
        raise ValueError("normalized/symmetry leakage gate did not pass")
    episodes = {}
    for name in report["episode_manifests"]:
        data = (Path(manifest_dir) / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != report["episode_manifest_sha256"][name]:
            raise ValueError(f"frozen manifest hash mismatch: {name}")
        episodes[name] = json.loads(data)
        validate_episode(episodes[name])
    if not episodes:
        raise ValueError("no frozen manifests listed")
    first = next(iter(episodes.values()))
    for episode in episodes.values():
        if episode["candidates"] != first["candidates"] or episode["support"] != first["support"]:
            raise ValueError("question-size manifests are not paired")
    return episodes


def handle_owners(episodes):
    """Map every referenced game handle to the player that manifest assigns it."""
    owners = {}
    for episode in episodes.values():
        assigned = [(h, p) for p, hs in episode["support"].items() for h in hs]
        assigned += [(h, q["player_id"]) for q in episode["questions"] for h in q["game_ids"]]
        for handle, player in assigned:
            if owners.setdefault(handle, player) != player:
                raise ValueError(f"handle assigned to two players: {handle}")
    support = {h for e in episodes.values() for hs in e["support"].values() for h in hs}
    query = {h for e in episodes.values() for q in e["questions"] for h in q["game_ids"]}
    if support & query:
        raise ValueError("a support game is a query game in another manifest")
    return owners


def _process(chunk):
    out = []
    for handle, sgf_content, color in chunk:
        try:
            record = replay(sgf_content, color)
        except Exception as exc:  # tutorial drops games whose replay raises
            out.append((handle, f"replay_error:{type(exc).__name__}", None))
        else:
            out.append((handle, "ok" if len(record.targets) else "no_windows", record))
    return out


class _Writer:
    def __init__(self):
        self.parts = {key: [] for key in ARRAYS}
        self.stone_counts, self.target_counts, self.target_black = [], [], []
        self.handles, self.players = [], []

    def add(self, handle, player, record):
        for key in ARRAYS:
            self.parts[key].append(getattr(record, key))
        self.stone_counts.append(len(record.point))
        self.target_counts.append(len(record.targets))
        self.target_black.append(record.target_black)
        self.handles.append(handle)
        self.players.append(player)

    def select(self, keep):
        other = _Writer()
        other.parts = {key: [values[i] for i in keep] for key, values in self.parts.items()}
        for name in ("stone_counts", "target_counts", "target_black", "handles", "players"):
            setattr(other, name, [getattr(self, name)[i] for i in keep])
        return other

    def save(self, directory, *, labels):
        directory.mkdir(parents=True)
        dtypes = {"point": np.uint16, "black": bool, "start": np.int16, "end": np.int16,
                  "targets": np.int16}
        for key in ARRAYS:
            values = np.concatenate(self.parts[key]) if self.parts[key] else np.zeros(0)
            np.save(directory / f"{key}.npy", values.astype(dtypes[key]))
        np.save(directory / "stone_offsets.npy", np.concatenate(([0], np.cumsum(self.stone_counts))).astype(np.int64))
        np.save(directory / "target_offsets.npy", np.concatenate(([0], np.cumsum(self.target_counts))).astype(np.int64))
        np.save(directory / "target_black.npy", np.array(self.target_black, dtype=bool))
        games = {"handles": self.handles}
        if labels:
            names = sorted(set(self.players))
            lookup = {p: i for i, p in enumerate(names)}
            games["players"] = names
            np.save(directory / "game_player.npy", np.array([lookup[p] for p in self.players], dtype=np.int32))
        (directory / "games.json").write_text(json.dumps(games))


def preprocess(paths, index_database, manifest_dir, index_report, overlap_report, output,
               *, workers=1, chunk_size=256):
    """Decode meta-train games and frozen episode games into compact stores."""
    paths = sorted((Path(p).absolute() for p in paths), key=lambda p: p.name)
    index_database, output = Path(index_database).absolute(), Path(output)
    if not paths or len({p.name for p in paths}) != len(paths):
        raise ValueError("supply CSVs with unique basenames")
    if output.exists():
        raise FileExistsError(output)
    episodes = load_frozen_episodes(manifest_dir, index_report, overlap_report)
    owners = handle_owners(episodes)
    candidates = set(next(iter(episodes.values()))["candidates"])
    partial = output.with_name(output.name + ".partial")
    partial.mkdir(parents=True)  # fails if a stale/concurrent partial exists
    counts, statuses = Counter(), Counter()
    writers = {"train": _Writer(), "eval": _Writer()}
    seen_eval = set()
    with closing(sqlite3.connect(index_database.as_uri() + "?mode=ro", uri=True)) as index:
        if {name for (name,) in index.execute("SELECT DISTINCT file FROM games")} != {p.name for p in paths}:
            raise ValueError("CSV files differ from frozen index")
        splits = dict(index.execute("SELECT player_id, split FROM players"))
        if any(splits.get(p) != "val" for p in candidates):
            raise ValueError("an episode candidate is not a meta-val identity")
        for handle, owner in owners.items():
            file, ordinal = handle.rsplit(":", 1)
            row = index.execute("SELECT player_id, split FROM games WHERE file=? AND ordinal=?",
                                (file, int(ordinal))).fetchone()
            if row != (owner, "val"):
                raise ValueError(f"manifest handle not bound to its meta-val owner: {handle}")
        csv.field_size_limit(10_000_000)
        context = get_context("spawn")
        pool = context.Pool(workers) if workers > 1 else None
        try:
            for path in paths:
                jobs, labels = [], {}
                indexed = iter(index.execute(
                    "SELECT ordinal, player_id, color, split, sgf_sha256 FROM games WHERE file=? ORDER BY ordinal",
                    (path.name,)))
                with path.open(newline="", encoding="utf-8-sig") as handle:
                    for ordinal, row in enumerate(csv.DictReader(handle), 1):
                        expected = next(indexed, None)
                        content = row.get("sgf_content")
                        if (expected is None or content is None or expected[:2] != (ordinal, row.get("player_id"))
                                or expected[2] != (row.get("color") or "").upper()
                                or hashlib.sha256(content.encode()).digest() != expected[4]):
                            raise ValueError(f"CSV/index mismatch: {path.name}:{ordinal}")
                        key = f"{path.name}:{ordinal}"
                        counts["rows"] += 1
                        if expected[3] == "train":
                            if expected[1] in candidates:
                                raise AssertionError("candidate found in meta-train split")
                            labels[key] = ("train", expected[1])
                        elif key in owners:
                            labels[key] = ("eval", None)
                            seen_eval.add(key)
                        else:
                            counts["val_rows_not_in_episodes_skipped"] += 1
                            continue
                        jobs.append((key, content, expected[2]))
                if next(indexed, None) is not None:
                    raise ValueError(f"index has extra rows: {path.name}")
                chunks = [jobs[i:i + chunk_size] for i in range(0, len(jobs), chunk_size)]
                results = pool.imap(_process, chunks) if pool else map(_process, chunks)
                for chunk in results:
                    for key, status, record in chunk:
                        dest, player = labels[key]
                        statuses[f"{dest}:{status}"] += 1
                        if status == "ok":
                            writers[dest].add(key, player, record)
        finally:
            if pool:
                pool.close()
                pool.join()
    if seen_eval != set(owners):
        raise ValueError("some frozen episode games were not found in the CSVs")
    train = writers["train"]
    per_player = Counter(train.players)
    keep = [i for i, p in enumerate(train.players) if per_player[p] >= MIN_GAMES]
    writers["train"] = train = train.select(keep)
    if set(train.players) & candidates or set(train.handles) & set(owners):
        raise AssertionError("meta-train store overlaps frozen episodes")
    ok_eval = set(writers["eval"].handles)
    first = next(iter(episodes.values()))
    if any(not ok_eval & set(hs) for hs in first["support"].values()):
        raise ValueError("a candidate has no support game with tutorial windows")
    train.save(partial / "train", labels=True)
    writers["eval"].save(partial / "eval", labels=False)
    meta = {
        "format": FORMAT, "tutorial_commit": TUTORIAL_COMMIT,
        "feature": "tutorial SGFParsePlayerIdentification windows (17x19x19), stored as stone intervals",
        "index_database": str(index_database), "index_database_sha256": sha256_file(index_database),
        "index_report_sha256": sha256_file(index_report),
        "overlap_report_sha256": sha256_file(overlap_report),
        "manifest_sha256": {name: hashlib.sha256((Path(manifest_dir) / name).read_bytes()).hexdigest()
                            for name in episodes},
        "csv_files": [p.name for p in paths],
        "counts": dict(counts), "game_status": dict(sorted(statuses.items())),
        "train_games": len(train.handles), "train_players": len(per_player),
        "train_players_kept": len(set(train.players)),
        "train_windows": int(sum(train.target_counts)),
        "eval_games": len(writers["eval"].handles), "episode_games": len(owners),
        "eval_windows": int(sum(writers["eval"].target_counts)),
        "min_games_per_train_player": MIN_GAMES,
    }
    (partial / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    os.replace(partial, output)
    return meta


class Store:
    """Memory-mapped compact store; ``windows(i)`` rebuilds tutorial windows."""

    def __init__(self, directory):
        directory = Path(directory)
        load = lambda name: np.load(directory / f"{name}.npy", mmap_mode="r")
        self.point, self.black, self.start, self.end, self.targets = (load(k) for k in ARRAYS)
        self.stone_offsets, self.target_offsets = load("stone_offsets"), load("target_offsets")
        self.target_black = load("target_black")
        games = json.loads((directory / "games.json").read_text())
        self.handles = games["handles"]
        self.players = games.get("players")
        self.game_player = load("game_player") if self.players is not None else None
        if not (len(self.handles) == len(self.target_black) == len(self.stone_offsets) - 1
                == len(self.target_offsets) - 1):
            raise ValueError(f"inconsistent store: {directory}")

    def __len__(self):
        return len(self.handles)

    def n_windows(self, i):
        return int(self.target_offsets[i + 1] - self.target_offsets[i])

    def windows(self, i, subset=None):
        s0, s1 = self.stone_offsets[i], self.stone_offsets[i + 1]
        targets = np.asarray(self.targets[self.target_offsets[i]:self.target_offsets[i + 1]])
        if subset is not None:
            targets = targets[subset]
        return windows(self.point[s0:s1], self.black[s0:s1], self.start[s0:s1],
                       self.end[s0:s1], targets, bool(self.target_black[i]))


def open_store(output, split):
    meta = json.loads((Path(output) / "meta.json").read_text())
    if meta.get("format") != FORMAT:
        raise ValueError("unknown store format")
    return meta, Store(Path(output) / split)
