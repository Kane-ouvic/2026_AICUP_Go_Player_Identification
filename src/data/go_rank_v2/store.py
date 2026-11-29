"""On-disk game store: one directory per official CSV, memory-mapped .npy arrays.

Games keep CSV order, so ``game_index == row_idx - 2`` (header is row 1). A game
that failed to parse is kept as an empty record with ``ok == False`` so indices
stay aligned with Stage-0 question references.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .encode import GameRecord

RANKS = ('D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D')
FORMAT = 'go-rank-v2-store-v1'
ARRAYS = ('moves', 'movers', 'move_off', 'stone_pos', 'stone_black', 'stone_start', 'stone_end', 'stone_off',
          'row_idx', 'rank', 'target_black', 'ok')


class FileStoreWriter:
    def __init__(self):
        self.moves = []; self.movers = []; self.move_off = [0]
        self.stone_pos = []; self.stone_black = []; self.stone_start = []; self.stone_end = []; self.stone_off = [0]
        self.row_idx = []; self.rank = []; self.target_black = []; self.ok = []; self.player_id = []; self.game_id = []

    def add(self, record, *, row_idx, rank, target_black, player_id, game_id, ok=True):
        if record is None:
            record = GameRecord(np.zeros(0, np.int16), np.zeros(0, bool), np.zeros(0, np.uint16), np.zeros(0, bool),
                                np.zeros(0, np.int16), np.zeros(0, np.int16))
        self.moves.append(record.moves); self.movers.append(record.movers)
        self.move_off.append(self.move_off[-1] + len(record.moves))
        self.stone_pos.append(record.stone_pos); self.stone_black.append(record.stone_black)
        self.stone_start.append(record.stone_start); self.stone_end.append(record.stone_end)
        self.stone_off.append(self.stone_off[-1] + len(record.stone_pos))
        self.row_idx.append(row_idx); self.rank.append(RANKS.index(rank)); self.target_black.append(target_black)
        self.ok.append(bool(ok)); self.player_id.append(player_id); self.game_id.append(game_id)

    def save(self, directory, *, file_idx, csv_name, csv_sha256):
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
        cat = lambda parts, dtype: (np.concatenate(parts) if parts else np.zeros(0, dtype)).astype(dtype, copy=False)
        arrays = {
            'moves': cat(self.moves, np.int16), 'movers': cat(self.movers, bool), 'move_off': np.asarray(self.move_off, np.int64),
            'stone_pos': cat(self.stone_pos, np.uint16), 'stone_black': cat(self.stone_black, bool),
            'stone_start': cat(self.stone_start, np.int16), 'stone_end': cat(self.stone_end, np.int16),
            'stone_off': np.asarray(self.stone_off, np.int64), 'row_idx': np.asarray(self.row_idx, np.int32),
            'rank': np.asarray(self.rank, np.int8), 'target_black': np.asarray(self.target_black, bool), 'ok': np.asarray(self.ok, bool),
        }
        for name, arr in arrays.items():
            np.save(directory / f'{name}.npy', arr, allow_pickle=False)
        np.save(directory / 'player_id.npy', np.asarray(self.player_id, dtype='U32'), allow_pickle=False)
        np.save(directory / 'game_id.npy', np.asarray(self.game_id, dtype='U32'), allow_pickle=False)
        meta = {'format': FORMAT, 'file_idx': file_idx, 'csv_name': csv_name, 'csv_sha256': csv_sha256,
                'games': len(self.ok), 'ok': int(sum(self.ok)), 'failed': int(len(self.ok) - sum(self.ok)),
                'moves': int(arrays['move_off'][-1]), 'stones': int(arrays['stone_off'][-1])}
        (directory / 'meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
        return meta


class FileStore:
    def __init__(self, directory):
        self.dir = Path(directory)
        self.meta = json.loads((self.dir / 'meta.json').read_text())
        if self.meta.get('format') != FORMAT:
            raise ValueError(f'Unexpected store format in {self.dir}')
        for name in ARRAYS:
            setattr(self, name, np.load(self.dir / f'{name}.npy', mmap_mode='r', allow_pickle=False))
        self.player_id = np.load(self.dir / 'player_id.npy', allow_pickle=False)
        self.game_id = np.load(self.dir / 'game_id.npy', allow_pickle=False)
        self.n = int(self.meta['games'])
        if not (len(self.ok) == self.n == len(self.move_off) - 1 == len(self.stone_off) - 1):
            raise ValueError('Store arrays are inconsistent')

    def record(self, g):
        a, b = int(self.move_off[g]), int(self.move_off[g + 1])
        c, d = int(self.stone_off[g]), int(self.stone_off[g + 1])
        return GameRecord(np.asarray(self.moves[a:b]), np.asarray(self.movers[a:b]), np.asarray(self.stone_pos[c:d]),
                          np.asarray(self.stone_black[c:d]), np.asarray(self.stone_start[c:d]), np.asarray(self.stone_end[c:d]))


class GameStore:
    def __init__(self, root):
        self.root = Path(root)
        manifest = json.loads((self.root / 'store_manifest.json').read_text())
        self.files = [FileStore(self.root / entry['dir']) for entry in manifest['files']]
        self.manifest = manifest
        for file_idx, fs in enumerate(self.files):
            if fs.meta['file_idx'] != file_idx:
                raise ValueError('Store file order mismatch')

    def game_index(self, file_idx, row_idx):
        g = int(row_idx) - 2
        fs = self.files[file_idx]
        if not 0 <= g < fs.n or int(fs.row_idx[g]) != int(row_idx):
            raise KeyError((file_idx, row_idx))
        return g

    def record(self, file_idx, g):
        return self.files[file_idx].record(g)

    def ok(self, file_idx, g):
        return bool(self.files[file_idx].ok[g])

    def target_black(self, file_idx, g):
        return bool(self.files[file_idx].target_black[g])

    def rank(self, file_idx, g):
        return int(self.files[file_idx].rank[g])

    def player(self, file_idx, g):
        return str(self.files[file_idx].player_id[g])
