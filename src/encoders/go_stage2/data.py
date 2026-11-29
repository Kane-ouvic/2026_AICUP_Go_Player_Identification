"""Stage-2 data: every target move of a game (openings included) as model input.

The Stage-1 store keeps each game as stone lifetime intervals. A stone placed by
non-pass move ``t`` has ``start == t + 1``, so the target player's moves are the
own-colour stones sorted by ``start``. Unlike the tutorial windows this includes
the first seven moves (history planes before move 0 are simply empty) and keeps
the *played point* of each move, which the tutorial discards.

Per move the model receives the 17 tutorial planes (8 own + 8 opponent history
snapshots before the move, colour plane), the played point and the snapshot time.
Suicide moves (stone removed immediately) are not representable in the interval
store and are skipped; they are extremely rare in real games.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

from go_stage1.features import HISTORY, PLANES, SIZE, windows
from go_stage1.store import Store, open_store

RANKS = ("1D", "2D", "3D", "4D", "5D", "6D", "A", "B", "C", "D")
NO_MOVE = SIZE * SIZE  # pad index for the point embedding


def _symmetry_tables():
    rows, cols = np.divmod(np.arange(SIZE * SIZE), SIZE)
    tables = []
    for k in range(4):
        for flip in (False, True):
            r, c = rows, cols
            for _ in range(k):  # rotate 90 degrees: (r, c) -> (c, SIZE-1-r)
                r, c = c, SIZE - 1 - r
            if flip:
                c = SIZE - 1 - c
            tables.append((r * SIZE + c).astype(np.uint16))
    return np.stack(tables)


SYMMETRY = _symmetry_tables()  # (8, 361): point -> transformed point


def rank_of_handle(handle):
    """``train_3D.csv:17`` -> 2 (index into RANKS); unknown files -> -1."""
    name = handle.rsplit(":", 1)[0]
    for i, rank in enumerate(RANKS):
        if name == f"train_{rank}.csv":
            return i
    return -1


def game_moves(point, black, start, target_black):
    """Return (times, points) of the target player's moves in game order."""
    own = np.asarray(black, dtype=bool) == bool(target_black)
    times = np.asarray(start, dtype=np.int32)[own] - 1
    order = np.argsort(times, kind="stable")
    return times[order], np.asarray(point, dtype=np.int32)[own][order]


def store_game(store, i):
    """Interval arrays of one stored game."""
    s0, s1 = store.stone_offsets[i], store.stone_offsets[i + 1]
    return (np.asarray(store.point[s0:s1]), np.asarray(store.black[s0:s1]),
            np.asarray(store.start[s0:s1]), np.asarray(store.end[s0:s1]),
            bool(store.target_black[i]))


def move_planes(point, black, start, end, target_black, times, symmetry=0):
    """17-plane uint8 windows before each of ``times`` under one board symmetry."""
    point = SYMMETRY[symmetry][np.asarray(point, dtype=np.int64)]
    return windows(point, black, start, end, times, target_black)


def game_tensors(point, black, start, end, target_black, *, max_moves, rng=None, symmetry=0):
    """Encode one game as (planes, points, times); at most ``max_moves`` moves.

    With ``rng`` a random contiguous chunk of ``max_moves`` moves is used, as in
    the chess stylometry model's 32-move training windows; otherwise the first
    ``max_moves`` moves are used.
    """
    times, points = game_moves(point, black, start, target_black)
    if len(times) > max_moves:
        offset = int(rng.integers(len(times) - max_moves + 1)) if rng is not None else 0
        times, points = times[offset:offset + max_moves], points[offset:offset + max_moves]
    planes = move_planes(point, black, start, end, target_black, times, symmetry)
    points = SYMMETRY[symmetry][points].astype(np.int64)
    return planes, points, times.astype(np.int64)


def collate_games(items):
    """Pad a list of (planes, points, times[, extra...]) to one batch with a mask."""
    k = max(1, max(len(it[1]) for it in items))
    n = len(items)
    planes = np.zeros((n, k, PLANES, SIZE, SIZE), dtype=np.uint8)
    points = np.full((n, k), NO_MOVE, dtype=np.int64)
    times = np.zeros((n, k), dtype=np.int64)
    mask = np.zeros((n, k), dtype=bool)
    for i, it in enumerate(items):
        m = len(it[1])
        planes[i, :m], points[i, :m], times[i, :m], mask[i, :m] = it[0], it[1], it[2], True
    batch = {"planes": torch.from_numpy(planes), "points": torch.from_numpy(points),
             "times": torch.from_numpy(times), "mask": torch.from_numpy(mask)}
    if len(items[0]) > 3:
        batch["extra"] = torch.as_tensor(np.array([it[3] for it in items]))
    return batch


class GameDataset(Dataset):
    """Map-style access to stored games for embedding (first ``max_moves`` moves)."""

    def __init__(self, store_dir, split, indices, max_moves):
        self.store_dir, self.split, self.max_moves = str(store_dir), split, max_moves
        self.indices = np.asarray(indices, dtype=np.int64)
        self._store = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        if self._store is None:
            self._store = open_store(self.store_dir, self.split)[1]
        i = int(self.indices[j])
        planes, points, times = game_tensors(*store_game(self._store, i), max_moves=self.max_moves)
        return planes, points, times, i


def player_games(store):
    """List of game-index arrays per player index of a labelled store."""
    labels = np.asarray(store.game_player)
    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(len(store.players) + 1))
    return [order[bounds[i]:bounds[i + 1]] for i in range(len(store.players))]


def dev_split(store, *, seed, n_dev, min_games):
    """Deterministically hold out ``n_dev`` prolific meta-train players for model selection."""
    if n_dev < 5:
        raise ValueError("the dev episode needs at least five candidates for top-5 scoring")
    games = player_games(store)
    eligible = [p for p in range(len(store.players)) if len(games[p]) >= min_games]
    if len(eligible) < n_dev:
        raise ValueError(f"need {n_dev} dev players with >= {min_games} games; found {len(eligible)}")
    keyed = sorted(eligible, key=lambda p: hashlib.sha256(f"dev{seed}\0{store.players[p]}".encode()).hexdigest())
    dev = sorted(keyed[:n_dev])
    train = sorted(set(range(len(store.players))) - set(dev))
    return train, dev


def dev_episode(store, dev_players, *, seed, support_games, query_games):
    """One question per dev player: disjoint support/query games (never used in training)."""
    games = player_games(store)
    rng = np.random.default_rng(seed)
    support, queries = {}, []
    for p in dev_players:
        g = rng.permutation(games[p])
        if len(g) < support_games + query_games:
            raise ValueError("dev player lacks games for the dev episode")
        support[p] = g[:support_games].tolist()
        queries.append((p, g[support_games:support_games + query_games].tolist()))
    return support, queries


class GE2EBatches(IterableDataset):
    """Yield GE2E batches: ``n_players`` players x ``m_games`` games x ``k_moves`` moves."""

    def __init__(self, store_dir, train_players, *, n_players, m_games, k_moves, steps, seed,
                 symmetry_augment=False):
        _, store = open_store(store_dir, "train")
        games = player_games(store)
        self.players = np.array([p for p in train_players if len(games[p]) >= m_games], dtype=np.int64)
        if len(self.players) < n_players:
            raise ValueError("not enough training players with m_games games")
        self.games = games
        self.ranks = np.array([rank_of_handle(h) for h in store.handles], dtype=np.int64)
        self.store_dir, self.n, self.m, self.k = str(store_dir), n_players, m_games, k_moves
        self.steps, self.seed, self.symmetry_augment = steps, seed, symmetry_augment
        self.epoch = 0
        self._store = None

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nworkers = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(self.seed + 1000 * self.epoch + wid)
        if self._store is None:
            self._store = open_store(self.store_dir, "train")[1]
        for _ in range(self.steps // nworkers):
            chosen = rng.choice(self.players, self.n, replace=False)
            items, labels, ranks = [], [], []
            for local, p in enumerate(chosen):
                for g in rng.choice(self.games[p], self.m, replace=False):
                    sym = int(rng.integers(8)) if self.symmetry_augment else 0
                    items.append(game_tensors(*store_game(self._store, int(g)), max_moves=self.k,
                                              rng=rng, symmetry=sym))
                    labels.append(local)
                    ranks.append(self.ranks[int(g)])
            batch = collate_games(items)
            batch["player"] = torch.tensor(labels)
            batch["rank"] = torch.tensor(ranks)
            yield batch


def load_meta(store_dir):
    return json.loads((Path(store_dir) / "meta.json").read_text())
