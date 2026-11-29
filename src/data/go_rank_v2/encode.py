"""SGF -> compact replay record: move list plus stone lifetime intervals.

A stone placed by move ``i`` (0-based over all B/W nodes, passes included) is
visible in the position *before* every move ``j`` with ``start <= j < end``,
where ``start = i + 1`` and ``end`` is one past the move that captured it
(``OPEN_END`` if never captured). Setup stones (AB/AW) get ``start = 0``.
Replay uses sgfmill so capture/self-capture semantics match the official
tutorial parser; the interval form lets any position be rebuilt in numpy.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

SIZE = 19
N = SIZE * SIZE
PASS = N
OPEN_END = np.iinfo(np.int16).max


@dataclass(frozen=True)
class GameRecord:
    moves: np.ndarray        # int16, point index row*19+col, or PASS
    movers: np.ndarray       # bool, True when the mover is black
    stone_pos: np.ndarray    # uint16
    stone_black: np.ndarray  # bool
    stone_start: np.ndarray  # int16, first move index whose pre-position holds the stone
    stone_end: np.ndarray    # int16, first move index whose pre-position no longer holds it

    def __len__(self):
        return len(self.moves)


def encode_sgf(content: str) -> GameRecord:
    from sgfmill import boards, sgf
    game = sgf.Sgf_game.from_string(content)
    if game.get_size() != SIZE:
        raise ValueError(f'unsupported board size {game.get_size()}')
    board = boards.Board(SIZE)
    live = {}
    stones = []
    moves = []
    movers = []
    root = game.get_root()
    black_setup, white_setup, empty_setup = root.get_setup_stones()
    if black_setup or white_setup or empty_setup:
        board.apply_setup(black_setup, white_setup, empty_setup)
        for point in black_setup:
            live[point] = (True, 0)
        for point in white_setup:
            live[point] = (False, 0)
    i = 0
    for node in game.get_main_sequence():
        color, move = node.get_move()
        if color is None:
            continue
        black = color == 'b'
        if move is None:
            moves.append(PASS)
            movers.append(black)
            i += 1
            continue
        row, col = move
        nearby = [(r, c) for r, c in ((row, col), (row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
                  if 0 <= r < SIZE and 0 <= c < SIZE]
        before = [board.get(r, c) for r, c in nearby]
        board.play(row, col, color)  # raises ValueError on an occupied point
        live[(row, col)] = (black, i + 1)
        if any((was is not None or point == (row, col)) and board.get(*point) is None
               for point, was in zip(nearby, before)):
            for point in [p for p in live if board.get(*p) is None]:
                stone_black, began = live.pop(point)
                if began < i + 1:
                    stones.append((point, stone_black, began, i + 1))
        moves.append(row * SIZE + col)
        movers.append(black)
        i += 1
        if i >= OPEN_END - 1:
            raise ValueError('game too long')
    stones.extend((point, c, began, OPEN_END) for point, (c, began) in live.items())
    return GameRecord(
        moves=np.asarray(moves, dtype=np.int16),
        movers=np.asarray(movers, dtype=bool),
        stone_pos=np.asarray([r * SIZE + c for (r, c), *_ in stones], dtype=np.uint16),
        stone_black=np.asarray([c for _, c, _, _ in stones], dtype=bool),
        stone_start=np.asarray([s for *_, s, _ in stones], dtype=np.int16),
        stone_end=np.asarray([e for *_, e in stones], dtype=np.int16),
    )


def board_before(record: GameRecord, i: int) -> np.ndarray:
    """int8 board (1 black, -1 white) before move ``i``; for tests and audits."""
    out = np.zeros(N, dtype=np.int8)
    mask = (record.stone_start.astype(np.int32) <= i) & (i < record.stone_end.astype(np.int32))
    out[record.stone_pos[mask]] = np.where(record.stone_black[mask], 1, -1)
    return out.reshape(SIZE, SIZE)
