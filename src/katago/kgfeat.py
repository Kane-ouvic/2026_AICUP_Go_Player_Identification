"""KataGo v7 NN inputs (22 spatial + 19 global) and HumanSL metadata rows, Japanese rules.

Board logic and ladder search come from the KataGo v1.15.0 python code
(board.py / features.py, cloned to /work). This module replays a game once and
produces inputs for any set of positions:

* simple channels (stones, liberties, ko, move history) are vectorised;
* ladder results (channels 14-17) are cached per board, so dense extraction
  pays one ladder scan per board instead of three;
* two pieces the python reference leaves static follow the C++ analysis
  engine (nninputs.cpp fillRowV7, boardhistory.cpp makeBoardMoveAssumeLegal
  with preventEncore=true, the analysis default): global 14 (a pass would end
  the phase) and the 1-turn history cap after two consecutive passes.

Coordinates: store points are ``row * 19 + col`` with sgfmill rows counted from
the bottom; KataGo uses ``x = col`` and ``y = 18 - row`` (top row y=0).
Policy index = ``y * 19 + x``; pass = 361.
"""
from __future__ import annotations

import datetime
import re
import sys
import types
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402

KATAGO_PY = GP.path("katago_python")  # python/ folder of a KataGo v1.15.0 checkout
if str(KATAGO_PY) not in sys.path:
    sys.path.append(str(KATAGO_PY))  # appended: never shadows stdlib / site-packages

try:  # model_pytorch imports packaging only for a torch-version check; the baseline venv lacks it.
    import packaging.version  # noqa: F401
except ImportError:  # pragma: no cover - depends on venv
    _pk = types.ModuleType("packaging")
    _pv = types.ModuleType("packaging.version")
    _pv.parse = lambda s: tuple(int(x) for x in re.findall(r"\d+", str(s).split("+")[0])[:3])
    _pk.version = _pv
    sys.modules["packaging"] = _pk
    sys.modules["packaging.version"] = _pv

from board import Board  # noqa: E402
import features as kg_features  # noqa: E402
from sgfmetadata import SGFMetadata  # noqa: E402

for _m in (Board, kg_features, SGFMetadata):
    _f = sys.modules[_m.__module__].__file__ if hasattr(_m, "__module__") else _m.__file__
    if not str(_f).startswith(str(KATAGO_PY)):
        raise ImportError(f"unexpected module path {_f}")

SIZE = 19
N = SIZE * SIZE
PASS = N
NUM_BIN = 22
NUM_GLOBAL = 19
NUM_META = 192

JAPANESE = {
    "koRule": "KO_SIMPLE", "scoringRule": "SCORING_TERRITORY", "taxRule": "TAX_SEKI",
    "multiStoneSuicideLegal": False, "hasButton": False, "encorePhase": 0,
    "passWouldEndPhase": False, "whiteKomi": 6.5, "asymPowersOfTwo": 0.0,
}

_B = Board(SIZE)
LOCS = np.asarray([_B.loc(x, y) for y in range(SIZE) for x in range(SIZE)], dtype=np.int64)  # tensor pos -> loc
POS_OF_LOC = {int(loc): pos for pos, loc in enumerate(LOCS)}
_FEAT = kg_features.Features({"version": 15}, SIZE)


def store_to_pos(m: int) -> int:
    """Store point (sgfmill row from bottom * 19 + col) or 361 -> KataGo tensor pos."""
    m = int(m)
    if m == PASS:
        return PASS
    row, col = divmod(m, SIZE)
    return (SIZE - 1 - row) * SIZE + col


def pos_to_loc(pos: int) -> int:
    return Board.PASS_LOC if pos == PASS else int(LOCS[pos])


# ---------------------------------------------------------------- metadata
INVERSE_RANK = {f"{d}d": 10 - d for d in range(1, 10)}
INVERSE_RANK.update({f"{k}k": 9 + k for k in range(1, 21)})  # 1k=10 ... 20k=29
PROFILE_NAMES = [f"{k}k" for k in range(20, 0, -1)] + [f"{d}d" for d in range(1, 10)]  # weak -> strong


def rank_profile_meta(rank: str, rank_white: str | None = None) -> SGFMetadata:
    """C++ SGFMetadata::getProfile("rank_<rank>") (makeBasicRankProfile, preAZ=false)."""
    return SGFMetadata(
        inverseBRank=INVERSE_RANK[rank], inverseWRank=INVERSE_RANK[rank_white or rank],
        bIsHuman=True, wIsHuman=True, gameRatednessIsUnknown=True,
        tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=1200.0, periodTimeSeconds=30.0, byoYomiPeriods=5,
        gameDate=datetime.date(2020, 3, 1), source=SGFMetadata.SOURCE_KGS,
    )


def meta_row(rank: str, next_black: bool = True, rank_white: str | None = None) -> np.ndarray:
    return rank_profile_meta(rank, rank_white).get_metadata_row("b" if next_black else "w", N).astype(np.float32)


# ---------------------------------------------------------------- ladders
def ladder_scan(board: Board):
    """iterLadders on a copy: list of (pos, color, libs, working_pos list)."""
    out = []

    def f(loc, pos, working):
        out.append((pos, int(board.board[loc]), int(board.num_liberties(loc)),
                    [POS_OF_LOC[int(w)] for w in working]))

    _FEAT.iterLadders(board, f)
    return out


# ---------------------------------------------------------------- replay
class GameReplay:
    """Replays one game; ``inputs(positions)`` returns NN inputs before each listed move."""

    def __init__(self, moves, movers_black, komi: float):
        self.pos = np.asarray([store_to_pos(m) for m in moves], dtype=np.int64)
        self.black = np.asarray(movers_black, dtype=bool)
        self.komi = float(komi)
        if len(self.pos) != len(self.black):
            raise ValueError("moves / movers length mismatch")

    def inputs(self, positions, check_python_reference: bool = False):
        positions = sorted(set(int(t) for t in positions))
        n_moves = len(self.pos)
        if positions and (positions[0] < 0 or positions[-1] >= n_moves):
            raise IndexError("position out of range")
        need = set()
        for t in positions:
            need.update(k for k in (t, t - 1, t - 2) if k >= 0)
        last = positions[-1] if positions else -1
        board = Board(SIZE)
        boards = {}
        # per move index i (state BEFORE move i), mirroring BoardHistory with preventEncore=true:
        # numApproxValidTurnsThisPhase, isPastNormalPhaseEnd, consecutiveEndingPasses
        valid = np.zeros(n_moves + 1, np.int32)
        past_end = np.zeros(n_moves + 1, bool)
        consec = np.zeros(n_moves + 1, np.int16)
        nb = np.zeros(n_moves + 1, np.int32)
        nw = np.zeros(n_moves + 1, np.int32)
        cur_valid, cur_past, cur_consec = 0, False, 0
        kg_boards = [] if check_python_reference else None
        kg_moves = [] if check_python_reference else None
        for i in range(last + 1):
            valid[i], past_end[i], consec[i] = cur_valid, cur_past, cur_consec
            nb[i] = board.num_non_pass_moves_made[Board.BLACK]
            nw[i] = board.num_non_pass_moves_made[Board.WHITE]
            if i in need:
                boards[i] = board.copy()
            if check_python_reference:
                kg_boards.append(board.copy())
            pla = Board.BLACK if self.black[i] else Board.WHITE
            loc = pos_to_loc(int(self.pos[i]))
            board.play(pla, loc)
            if check_python_reference:
                kg_moves.append((pla, loc))
            if cur_past:
                cur_valid = min(cur_valid, 1)
            cur_past = False
            cur_consec = cur_consec + 1 if loc == Board.PASS_LOC else 0
            cur_valid += 1
            if cur_consec >= 2:  # phase end under KO_SIMPLE territory rules; encore prevented
                cur_past = True
                cur_valid = min(cur_valid, 1)
        ladders = {k: ladder_scan(b) for k, b in boards.items()}

        n = len(positions)
        binp = np.zeros((n, NUM_BIN, N), dtype=np.uint8)
        glob = np.zeros((n, NUM_GLOBAL), dtype=np.float32)
        move = np.zeros(n, dtype=np.int16)
        pla_black = np.zeros(n, dtype=bool)
        for j, t in enumerate(positions):
            b = boards[t]
            pla = Board.BLACK if self.black[t] else Board.WHITE
            opp = 3 - pla
            pla_black[j] = pla == Board.BLACK
            move[j] = self.pos[t]
            stones = b.board[LOCS]
            own = stones == pla
            oth = stones == opp
            occ = own | oth
            libs = np.where(occ, b.group_liberty_count[np.where(occ, b.group_head[LOCS], 0)], 0)
            x = binp[j]
            x[0] = 1
            x[1] = own
            x[2] = oth
            x[3] = occ & (libs == 1)
            x[4] = occ & (libs == 2)
            x[5] = occ & (libs == 3)
            if b.simple_ko_point is not None:
                x[6, POS_OF_LOC[int(b.simple_ko_point)]] = 1
            # history (features 9-13, global 0-4)
            amount = min(1 if past_end[t] else 5, int(valid[t]))
            included = 0
            want = opp
            for k in range(1, amount + 1):
                mi = t - k
                mover = Board.BLACK if self.black[mi] else Board.WHITE
                if mover != want:
                    break
                included = k
                p = int(self.pos[mi])
                if p == PASS:
                    glob[j, k - 1] = 1.0
                else:
                    x[8 + k, p] = 1
                want = 3 - want
            # ladders 14-17
            for pos, color, nlib, working in ladders[t]:
                x[14, pos] = 1
                if color == opp and nlib > 1:
                    for w in working:
                        x[17, w] = 1
            prev_k = t - 1 if included >= 1 else t
            for pos, *_ in ladders[prev_k]:
                x[15, pos] = 1
            prev2_k = t - 2 if included >= 2 else prev_k
            for pos, *_ in ladders[prev2_k]:
                x[16, pos] = 1
            # globals
            white_self_komi = self.komi + float(nb[t] - nw[t])
            self_komi = white_self_komi if pla == Board.WHITE else -white_self_komi
            self_komi = max(min(self_komi, N + 1.0), -N - 1.0)
            glob[j, 5] = self_komi / 20.0
            glob[j, 9] = 1.0   # territory scoring
            glob[j, 10] = 1.0  # seki tax
            glob[j, 14] = 1.0 if consec[t] >= 1 else 0.0  # passWouldEndPhase
            if check_python_reference:
                ref_b, ref_g = python_reference(kg_boards, kg_moves, t, self.komi)
                if not (np.array_equal(ref_b, x) and np.array_equal(ref_g[[i for i in range(19) if i != 14]],
                                                                      glob[j, [i for i in range(19) if i != 14]])):
                    diff_b = np.nonzero((ref_b != x).any(1))[0].tolist()
                    diff_g = np.nonzero(ref_g != glob[j])[0].tolist()
                    raise AssertionError(f"python reference mismatch at t={t}: bin ch {diff_b} glob {diff_g}")
        return binp, glob, move, pla_black


def python_reference(kg_boards, kg_moves, t, komi):
    """Unmodified KataGo python Features.fill_row_features for the position before move t."""
    rules = dict(JAPANESE, whiteKomi=float(komi))
    feats = kg_features.Features({"version": 15}, SIZE)
    b = kg_boards[t]
    pla = kg_moves[t][0]
    bin_input = np.zeros((1, N, NUM_BIN), dtype=np.float32)
    glob_input = np.zeros((1, NUM_GLOBAL), dtype=np.float32)
    feats.fill_row_features(b, pla, 3 - pla, kg_boards, kg_moves[:t], t, rules, bin_input, glob_input, 0)
    return bin_input[0].T.astype(np.uint8), glob_input[0]


# ---------------------------------------------------------------- legality
def legal_mask_np(binp: np.ndarray) -> np.ndarray:
    """(n,22,361) inputs -> (n,362) bool legal mask (empty, not ko, not suicide; pass legal)."""
    n = binp.shape[0]
    b = binp.reshape(n, NUM_BIN, SIZE, SIZE).astype(bool)
    own, oth, l1, ko = b[:, 1], b[:, 2], b[:, 3], b[:, 6]
    empty = ~(own | oth)

    def nb_any(a):
        p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
        return p[:, :-2, 1:-1] | p[:, 2:, 1:-1] | p[:, 1:-1, :-2] | p[:, 1:-1, 2:]

    saves = nb_any(empty) | nb_any(oth & l1) | nb_any(own & ~l1)
    legal = empty & ~ko & saves
    return np.concatenate([legal.reshape(n, N), np.ones((n, 1), bool)], axis=1)


def pack_bin(binp: np.ndarray) -> np.ndarray:
    """(n,22,361) uint8 {0,1} -> (n,22,46) uint8 packed (big-endian bit order)."""
    return np.packbits(binp.astype(np.uint8), axis=2)


def unpack_bin_np(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=2, count=N)
