"""Compact, bit-identical re-implementation of the tutorial's player windows.

The official tutorial (`utils.SGFParsePlayerIdentification.extract_features`,
commit 359e06f) replays the SGF main line on a 19x19 `sgfmill` board. Before
each non-pass move it snapshots the board; when the move belongs to the target
colour and at least eight snapshots exist it emits a (17, 19, 19) window:
eight target-stone planes (oldest to newest), eight opponent planes, and a
colour plane (ones for black, zeros for white). It writes every window of
every game to gzip files (~15 GB, ~1M files).

Here a game is stored as stone lifetime intervals instead: a stone placed by
non-pass move ``m`` is visible in snapshots ``m+1 <= t < end``, where ``end``
is one past the move that captured it. Any tutorial window is reconstructed
exactly from those intervals; `tests/test_stage1.py` asserts equality against
a vendored copy of the tutorial parser.
"""

from dataclasses import dataclass

import numpy as np
from sgfmill import boards, sgf

SIZE = 19
HISTORY = 8
PLANES = 2 * HISTORY + 1
OPEN_END = np.iinfo(np.int16).max


@dataclass(frozen=True)
class GameRecord:
    point: np.ndarray       # uint16 row*19+col of each stone interval
    black: np.ndarray       # bool, stone colour is black
    start: np.ndarray       # int16 first snapshot containing the stone
    end: np.ndarray         # int16 first snapshot no longer containing it
    targets: np.ndarray     # int16 snapshot index of each target-colour window
    target_black: bool


def replay(sgf_content, target_color):
    """Replay as the tutorial does; raise exactly where its replay raises."""
    target = target_color.lower()
    if target not in ("b", "w"):
        raise ValueError(f"invalid target colour {target_color!r}")
    game = sgf.Sgf_game.from_string(sgf_content)
    board = boards.Board(SIZE)
    live, stones, targets = {}, [], []
    t = 0
    for node in game.get_main_sequence()[1:]:  # tutorial skips the root node
        color, move = node.get_move()
        if move is None:  # passes and move-less nodes add no snapshot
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
        # Any capture or self-capture removes a group touching the played point.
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


def windows(point, black, start, end, targets, target_black):
    """Return uint8 windows of shape (len(targets), 17, 19, 19)."""
    targets = np.asarray(targets, dtype=np.int32)
    out = np.zeros((len(targets), PLANES, SIZE * SIZE), dtype=np.uint8)
    if not len(targets):
        return out.reshape(0, PLANES, SIZE, SIZE)
    times = targets[:, None] - np.arange(HISTORY - 1, -1, -1)  # oldest -> newest
    present = ((np.asarray(start, np.int32) <= times[..., None]) &
               (times[..., None] < np.asarray(end, np.int32)))  # (n, 8, stones)
    own = np.asarray(black, dtype=bool) == bool(target_black)
    window, step, stone = np.nonzero(present)
    out[window, step + np.where(own[stone], 0, HISTORY), np.asarray(point)[stone]] = 1
    if target_black:
        out[:, 2 * HISTORY] = 1
    return out.reshape(len(targets), PLANES, SIZE, SIZE)


def record_windows(record, subset=None):
    targets = record.targets if subset is None else record.targets[subset]
    return windows(record.point, record.black, record.start, record.end,
                   targets, record.target_black)
