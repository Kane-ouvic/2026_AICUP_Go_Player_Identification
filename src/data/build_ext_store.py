#!/usr/bin/env python3
"""Build a ``go-stage1-store-v1`` training store from consolidated external games.

Input (untrusted, parsed as JSON only):
  <consolidated>/<src>/part-*.jsonl.gz, one object per line:
  {"src", "gid", "pb", "pw", "br", "wr", "dt", "re", "km", "ha", "n", "mv"}
  ``mv`` = 2-letter SGF points (aa..ss), Black first, strictly alternating, no passes.
  A player is (src, 16-hex hash); every game can give two (player, colour) entries.

Output: <out>/meta.json and <out>/train/ in exactly the layout written by
``go_stage1.store._Writer.save`` (point/black/start/end/targets/stone_offsets/
target_offsets/target_black/game_player .npy + games.json), so ``open_store(out, "train")``,
``player_games`` and ``store_game`` work unchanged. One store entry = one
(player, game, colour); handles are ``<src>:<gid>:<B|W>`` (``rank_of_handle`` -> -1).
<out>/build_stats.json holds aggregate counts only.

Pipeline (multi-process, no per-game files):
  1. scan every part: validate lines, digest moves, record players (no replay);
  2. drop duplicate (src, gid) and duplicate move sequences (first occurrence wins);
  3. players with >= --min-games games (both colours) are candidates; each one's games
     are put in a seeded random order;
  4. replay the first --max-games games of every candidate (process pool, results in
     shard files of a few thousand games); games that are illegal under the original
     replay rules (move on an occupied point), suicides and simple-ko violations are
     dropped; players that lost games get the next ones of their order (refill rounds);
  5. players with fewer than --min-games legal games are dropped; the store is written.

The interval encoding mirrors ``go_stage1.features.replay`` line by line (same sgfmill
board, same capture bookkeeping), so a game gives bit-identical arrays to the
original builder (tested against store-521944).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import time
import zlib
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)

from go_stage1.features import HISTORY, OPEN_END, SIZE  # noqa: E402
from go_stage1.store import FORMAT  # noqa: E402
from sgfmill import boards  # noqa: E402

KIND = "external-games-v1"
MAX_LINE = 1 << 14            # bytes; a 1,500-move game is ~3.3 kB
SRC_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}\Z")
HEX16_RE = re.compile(r"[0-9a-fA-F]{16}\Z")
SAFE_GID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
PART_RE = re.compile(r"part-\d{1,9}\.jsonl\.gz\Z")
CSV_MOVE_RE = re.compile(r";\s*[BW]\[([a-t]{0,2})\]")
OK, OCCUPIED, SUICIDE, KO, NO_WINDOWS = range(5)
REPLAY_STATUS = {OCCUPIED: "occupied", SUICIDE: "suicide", KO: "ko_violation", NO_WINDOWS: "no_windows"}


# --------------------------------------------------------------------------- parsing
def digest64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def iter_lines(path):
    """Raw lines of a gzip file without the newline; an over-long line yields None."""
    with gzip.open(path, "rb") as handle:
        while True:
            line = handle.readline(MAX_LINE + 1)
            if not line:
                return
            if line.endswith(b"\n"):
                yield line[:-1]
            elif len(line) <= MAX_LINE:
                yield line  # last line without a newline
            else:
                while line and not line.endswith(b"\n"):
                    line = handle.readline(MAX_LINE + 1)
                yield None


def decode_moves(mv):
    """'pdqp..' -> uint16 points row*19+col with sgfmill rows (row 0 = bottom = 's')."""
    code = np.frombuffer(mv.encode("ascii"), dtype=np.uint8).reshape(-1, 2).astype(np.int16) - 97
    if code.size == 0 or code.min() < 0 or code.max() >= SIZE:
        return None
    return ((SIZE - 1 - code[:, 1]) * SIZE + code[:, 0]).astype(np.uint16)


def parse_line(raw, src, min_moves, max_moves, max_ha=0):
    """Validate one consolidated line -> (status, (gid, pb, pw, points) | None).

    ``src`` is the player namespace the line must declare; ``ha`` must be an int in [0, max_ha]
    (``ha`` 1 = no-komi game without setup stones)."""
    if raw is None:
        return "line_too_long", None
    if not raw.strip():
        return "blank", None
    try:
        obj = json.loads(raw)
    except (ValueError, RecursionError):
        return "bad_json", None
    if not isinstance(obj, dict):
        return "bad_json", None
    if obj.get("src") != src:
        return "wrong_src", None
    gid = obj.get("gid")
    if not isinstance(gid, str) or not 0 < len(gid) <= 256:
        return "bad_gid", None
    pb, pw = obj.get("pb"), obj.get("pw")
    if not (isinstance(pb, str) and isinstance(pw, str) and HEX16_RE.match(pb) and HEX16_RE.match(pw)):
        return "bad_player", None
    if any(not isinstance(obj.get(key, ""), str) for key in ("br", "wr", "dt", "re", "km")):
        return "bad_field", None
    ha = obj.get("ha", 0)
    if isinstance(ha, str) and ha.strip() in ("", "0"):
        ha = 0
    if type(ha) is not int:  # noqa: E721 - bool is not a handicap
        return "bad_field", None
    if not 0 <= ha <= max_ha:
        return "handicap", None
    n, mv = obj.get("n"), obj.get("mv")
    if type(n) is not int or not isinstance(mv, str) or n <= 0 or len(mv) != 2 * n or not mv.isascii():  # noqa: E721
        return "bad_moves", None
    if n < min_moves:
        return "too_short", None
    if n > max_moves:
        return "too_long", None
    pb, pw = pb.lower(), pw.lower()
    if pb == pw:
        return "same_player", None
    points = decode_moves(mv)
    if points is None:
        return "bad_coord", None
    return "ok", (gid, int(pb, 16), int(pw, 16), points)


def safe_gid(gid):
    if SAFE_GID_RE.match(gid):
        return gid
    return "h" + hashlib.blake2b(gid.encode("utf-8", "backslashreplace"), digest_size=8).hexdigest()


# --------------------------------------------------------------------------- replay
def replay_points(points):
    """Stone intervals of one alternating game, exactly as ``go_stage1.features.replay``.

    Returns (status, (point, black, start, end) | None). The board is sgfmill's, like the
    original; in addition to its ValueError on an occupied point, suicides and immediate
    simple-ko recaptures are reported (the original replay would accept both).
    """
    n = len(points)
    if n < HISTORY + 1:
        return NO_WINDOWS, None
    if n >= OPEN_END:
        return NO_WINDOWS, None
    board = boards.Board(SIZE)
    grid = board.board
    live, stones = {}, []
    ko = None
    for t, p in enumerate(points.tolist()):
        row, col = divmod(p, SIZE)
        color = "b" if t % 2 == 0 else "w"
        if grid[row][col] is not None:
            return OCCUPIED, None
        if (row, col) == ko:
            return KO, None
        nearby = [(r, c) for r, c in ((row, col), (row - 1, col), (row + 1, col),
                                      (row, col - 1), (row, col + 1))
                  if 0 <= r < SIZE and 0 <= c < SIZE]
        before = [grid[r][c] for r, c in nearby]
        ko = board.play(row, col, color)
        if grid[row][col] is None:
            return SUICIDE, None
        live[(row, col)] = (color, t + 1)
        if any((was is not None or point == (row, col)) and grid[point[0]][point[1]] is None
               for point, was in zip(nearby, before)):
            for point in [q for q in live if grid[q[0]][q[1]] is None]:
                stone_color, began = live.pop(point)
                if began < t + 1:
                    stones.append((point, stone_color, began, t + 1))
    stones.extend((point, c, began, OPEN_END) for point, (c, began) in live.items())
    return OK, (np.array([r * SIZE + c for (r, c), *_ in stones], dtype=np.uint16),
                np.array([c == "b" for _, c, _, _ in stones], dtype=bool),
                np.array([s for *_, s, _ in stones], dtype=np.int16),
                np.array([e for *_, e in stones], dtype=np.int16))


def target_first(black):
    """First snapshot index of a tutorial window for the colour (t >= HISTORY-1, own parity)."""
    parity = 0 if black else 1
    return HISTORY - 1 if (HISTORY - 1) % 2 == parity else HISTORY


def target_times(n_moves, black):
    return np.arange(target_first(black), n_moves, 2, dtype=np.int16)


# --------------------------------------------------------------------------- workers
def scan_part(task):
    directory, src, path, min_moves, max_moves, max_ha = task
    stat = os.stat(path)
    statuses = Counter()
    lines, gidd, mvd, pb, pw, nmv = [], [], [], [], [], []
    error = None
    gen = iter_lines(path)
    try:
        for ln, raw in enumerate(gen):
            status, rec = parse_line(raw, src, min_moves, max_moves, max_ha)
            statuses[status] += 1
            if status == "ok":
                gid, b, w, points = rec
                lines.append(ln)
                gidd.append(digest64(gid.encode("utf-8", "backslashreplace")))
                mvd.append(digest64(points.tobytes()))
                pb.append(b)
                pw.append(w)
                nmv.append(len(points))
    except (OSError, EOFError, zlib.error) as exc:  # truncated / corrupt gzip
        error = type(exc).__name__
    finally:
        gen.close()
    return {"dir": directory, "src": src, "path": path, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "statuses": dict(statuses), "error": error,
            "line": np.array(lines, dtype=np.int64), "gidd": np.array(gidd, dtype=np.uint64),
            "mvd": np.array(mvd, dtype=np.uint64), "pb": np.array(pb, dtype=np.uint64),
            "pw": np.array(pw, dtype=np.uint64), "n": np.array(nmv, dtype=np.int32)}


def replay_task(task):
    src, path, lines, games, mvd, shard, min_moves, max_moves, max_ha = task
    t0 = time.time()
    status = np.zeros(len(lines), dtype=np.uint8)
    parts = {"point": [], "black": [], "start": [], "end": []}
    counts, nmoves, gids = [], [], []
    j = 0
    gen = iter_lines(path)
    try:
        for ln, raw in enumerate(gen):
            if j == len(lines):
                break
            if ln < lines[j]:
                continue
            st, rec = parse_line(raw, src, min_moves, max_moves, max_ha)
            if st != "ok" or digest64(rec[3].tobytes()) != int(mvd[j]):
                raise RuntimeError(f"{path}: line {ln} changed since the scan")
            code, record = replay_points(rec[3])
            status[j] = code
            if code == OK:
                for key, value in zip(("point", "black", "start", "end"), record):
                    parts[key].append(value)
                counts.append(len(record[0]))
                nmoves.append(len(rec[3]))
                gids.append(safe_gid(rec[0]))
            j += 1
    finally:
        gen.close()
    if j != len(lines):
        raise RuntimeError(f"{path}: fewer lines than at scan time")
    dtypes = {"point": np.uint16, "black": bool, "start": np.int16, "end": np.int16}
    arrays = {k: (np.concatenate(v) if v else np.zeros(0, dtypes[k])).astype(dtypes[k]) for k, v in parts.items()}
    np.savez(shard, games=np.asarray(games, dtype=np.int64), status=status,
             ok_games=np.asarray(games, dtype=np.int64)[status == OK],
             stone_off=np.concatenate(([0], np.cumsum(counts, dtype=np.int64))).astype(np.int64),
             nmoves=np.array(nmoves, dtype=np.int32), gid=np.array(gids, dtype=str), **arrays)
    moves = int(np.sum(nmoves)) if nmoves else 0
    return {"shard": shard, "games": len(lines), "status": Counter(status.tolist()),
            "seconds": time.time() - t0, "moves": moves}


def csv_digests(path):
    """Move-sequence digests (all 8 board symmetries) of every game of a competition CSV."""
    csv.field_size_limit(10_000_000)
    rows, identity, any_sym = 0, [], []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            coords = [c for c in CSV_MOVE_RE.findall(row.get("sgf_content") or "") if len(c) == 2 and c != "tt"]
            if not coords:
                continue
            code = np.frombuffer("".join(coords).encode("ascii"), np.uint8).reshape(-1, 2).astype(np.int16) - 97
            if code.min() < 0 or code.max() >= SIZE:
                continue
            x, y = code[:, 0], code[:, 1]
            m = SIZE - 1
            for k, (xx, yy) in enumerate(((x, y), (m - x, y), (x, m - y), (m - x, m - y),
                                          (y, x), (m - y, x), (y, m - x), (m - y, m - x))):
                d = digest64(((m - yy) * SIZE + xx).astype(np.uint16).tobytes())
                any_sym.append(d)
                if k == 0:
                    identity.append(d)
    return {"path": str(path), "rows": rows, "identity": np.array(identity, dtype=np.uint64),
            "any": np.unique(np.array(any_sym, dtype=np.uint64))}


# --------------------------------------------------------------------------- helpers
def ranges_index(starts, lengths):
    """Concatenated arange(starts[i], starts[i] + lengths[i])."""
    lengths = np.asarray(lengths, dtype=np.int64)
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.cumsum(lengths)
    return np.arange(total, dtype=np.int64) - np.repeat(ends - lengths, lengths) + np.repeat(
        np.asarray(starts, dtype=np.int64), lengths)


def histogram(values, edges):
    values = np.asarray(values)
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        label = f"{lo}-{hi - 1}" if np.isfinite(hi) else f">={lo}"
        out[label] = int(((values >= lo) & (values < hi)).sum())
    return out


def list_sources(consolidated, sources):
    """'kgs,fox,fox_ha1=fox' -> {directory: (player namespace, sorted parts)}; 'all' = every directory."""
    consolidated = Path(consolidated)
    if sources in ("all", ""):
        specs = sorted(p.name for p in consolidated.iterdir() if p.is_dir() and SRC_RE.match(p.name))
    else:
        specs = sorted(set(s.strip() for s in sources.split(",") if s.strip()))
    plan = {}
    for spec in specs:
        directory, _, namespace = spec.partition("=")
        namespace = namespace or directory
        if not (SRC_RE.match(directory) and SRC_RE.match(namespace)):
            raise ValueError(f"invalid source {spec!r}")
        parts = sorted(p for p in (consolidated / directory).glob("part-*.jsonl.gz")
                       if PART_RE.match(p.name) and p.is_file() and not p.is_symlink())
        if not parts:
            raise ValueError(f"no part-*.jsonl.gz files in {consolidated / directory}")
        plan[directory] = (namespace, parts)
    if not plan:
        raise ValueError("no sources")
    return plan


class Pool:
    """multiprocessing fork pool, or in-process map for workers <= 1."""

    def __init__(self, workers):
        self.pool = get_context("fork").Pool(workers) if workers > 1 else None

    def imap(self, fn, tasks, ordered=True):
        if self.pool is None:
            return map(fn, tasks)
        return (self.pool.imap if ordered else self.pool.imap_unordered)(fn, tasks, chunksize=1)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


# --------------------------------------------------------------------------- build
def build(consolidated, sources, out, *, min_games=20, max_games=60, seed=0, workers=1,
          min_moves=80, max_moves=1500, max_ha=0, chunk_games=4000, overlap_csv=(), drop_overlap=False,
          skip_bad_parts=False, max_rounds=8, log=print):
    t_start = time.time()
    out = Path(out).absolute()
    if out.exists():
        raise FileExistsError(out)
    if not 1 <= min_games <= max_games:
        raise ValueError("need 1 <= min_games <= max_games")
    if min_moves < HISTORY + 1:
        raise ValueError(f"min_moves must be >= {HISTORY + 1}")
    plan = list_sources(consolidated, sources)
    src_names = sorted({ns for ns, _ in plan.values()})  # player namespaces
    partial = out.with_name(out.name + ".partial")
    partial.mkdir(parents=True)  # fails on a stale or concurrent build
    shard_dir = partial / "shards"
    shard_dir.mkdir()
    pool = Pool(workers)
    try:
        # ------------------------------------------------------------ 1. scan
        tasks = [(d, ns, str(p), min_moves, max_moves, max_ha) for d, (ns, parts) in sorted(plan.items())
                 for p in parts]
        scans = []
        for i, res in enumerate(pool.imap(scan_part, tasks), 1):
            if res["error"] and not skip_bad_parts:
                raise RuntimeError(f"unreadable part {res['path']}: {res['error']} (use --skip-bad-parts)")
            scans.append(res)
            if i % 20 == 0 or i == len(tasks):
                log(f"[scan] {i}/{len(tasks)} parts {time.time() - t_start:.0f}s", flush=True)
        t_scan = time.time()
        part_info = [{"dir": r["dir"], "src": r["src"], "name": Path(r["path"]).name, "bytes": r["size"],
                      "lines": int(sum(r["statuses"].values())), "error": r["error"]} for r in scans]
        good = [(i, r) for i, r in enumerate(scans) if not r["error"]]
        if not good:
            raise ValueError("no readable parts")
        g_src = np.concatenate([np.full(len(r["line"]), src_names.index(r["src"]), np.int16) for _, r in good])
        g_part = np.concatenate([np.full(len(r["line"]), i, np.int32) for i, r in good])
        g_line = np.concatenate([r["line"] for _, r in good])
        g_gidd = np.concatenate([r["gidd"] for _, r in good])
        g_mvd = np.concatenate([r["mvd"] for _, r in good])
        g_pb = np.concatenate([r["pb"] for _, r in good])
        g_pw = np.concatenate([r["pw"] for _, r in good])
        g_n = np.concatenate([r["n"] for _, r in good])
        n_games = len(g_line)
        per_dir = {d: {"namespace": ns, "parts": len(parts), "bad_parts": 0, "lines": 0, "line_status": Counter()}
                   for d, (ns, parts) in sorted(plan.items())}
        per_src = {s: {"directories": [d for d, (ns, _) in sorted(plan.items()) if ns == s],
                       "parts": sum(len(parts) for ns, parts in plan.values() if ns == s),
                       "bad_parts": 0, "lines": 0, "line_status": Counter()} for s in src_names}
        for r in scans:
            for d in (per_dir[r["dir"]], per_src[r["src"]]):
                d["bad_parts"] += int(bool(r["error"]))
                d["lines"] += int(sum(r["statuses"].values()))
                d["line_status"].update(r["statuses"])
        for d in per_dir.values():
            d["line_status"] = dict(sorted(d["line_status"].items()))
        log(f"[scan] {n_games:,} valid lines in {t_scan - t_start:.0f}s", flush=True)

        # ------------------------------------------------------------ 2. dedupe
        keep = np.ones(n_games, dtype=bool)
        for s, name in enumerate(src_names):
            idx = np.flatnonzero(g_src == s)
            _, first = np.unique(g_gidd[idx], return_index=True)
            mask = np.zeros(len(idx), dtype=bool)
            mask[first] = True
            keep[idx[~mask]] = False
            per_src[name]["duplicate_gid"] = int((~mask).sum())
        idx = np.flatnonzero(keep)
        _, first, inverse = np.unique(g_mvd[idx], return_index=True, return_inverse=True)
        first_mask = np.zeros(len(idx), dtype=bool)
        first_mask[first] = True
        dup = idx[~first_mask]
        dup_cross = g_src[dup] != g_src[idx[first]][inverse[~first_mask]]
        keep[dup] = False
        for s, name in enumerate(src_names):
            per_src[name]["duplicate_moves"] = int((g_src[dup] == s).sum())
            per_src[name]["duplicate_moves_first_seen_in_other_source"] = int(((g_src[dup] == s) & dup_cross).sum())

        overlap = None
        if overlap_csv:
            comp = list(pool.imap(csv_digests, [str(p) for p in overlap_csv]))
            comp_id = np.unique(np.concatenate([c["identity"] for c in comp]))
            comp_any = np.unique(np.concatenate([c["any"] for c in comp]))
            hit_id = np.isin(g_mvd, comp_id) & keep
            hit_any = np.isin(g_mvd, comp_any) & keep
            overlap = {"csv_files": [Path(c["path"]).name for c in comp], "csv_rows": int(sum(c["rows"] for c in comp)),
                       "dropped": bool(drop_overlap),
                       "games_identical": {n: int((hit_id & (g_src == s)).sum()) for s, n in enumerate(src_names)},
                       "games_identical_up_to_symmetry": {n: int((hit_any & (g_src == s)).sum())
                                                          for s, n in enumerate(src_names)}}
            if drop_overlap:
                keep &= ~hit_any
            log(f"[overlap] {int(hit_any.sum()):,} external games equal a competition game (any symmetry)",
                flush=True)
            del comp
        for s, name in enumerate(src_names):
            per_src[name]["unique_valid_games"] = int((keep & (g_src == s)).sum())

        # ------------------------------------------------------------ 3. players + order
        cand_player, cand_game, cand_colour = [], [], []
        player_src, player_hash = [], []
        available = []
        for s, name in enumerate(src_names):
            games = np.flatnonzero(keep & (g_src == s))
            hashes = np.concatenate([g_pb[games], g_pw[games]])
            uniq, inverse, counts = np.unique(hashes, return_inverse=True, return_counts=True)
            selected = counts >= min_games
            per_src[name]["players_seen"] = int(len(uniq))
            per_src[name]["players_with_min_games"] = int(selected.sum())
            gid_of = np.full(len(uniq), -1, dtype=np.int64)
            gid_of[selected] = len(player_src) + np.arange(int(selected.sum()))
            player_src.extend([s] * int(selected.sum()))
            player_hash.extend(uniq[selected].tolist())
            available.extend(counts[selected].tolist())
            colour = np.repeat(np.array([0, 1], dtype=np.int8), len(games))
            owner = gid_of[inverse]
            on = owner >= 0
            cand_player.append(owner[on])
            cand_game.append(np.concatenate([games, games])[on])
            cand_colour.append(colour[on])
        cand_player = np.concatenate(cand_player)
        cand_game = np.concatenate(cand_game)
        cand_colour = np.concatenate(cand_colour)
        n_players = len(player_src)
        if n_players == 0:
            raise ValueError(f"no player has >= {min_games} games")
        rng = np.random.default_rng(seed)
        order = np.lexsort((rng.random(len(cand_player)), cand_player))
        cand_player, cand_game, cand_colour = cand_player[order], cand_game[order], cand_colour[order]
        block = np.searchsorted(cand_player, np.arange(n_players + 1))
        position = np.arange(len(cand_player)) - block[cand_player]
        player_total = np.diff(block)

        # ------------------------------------------------------------ 4. replay rounds
        legal = np.full(n_games, -1, dtype=np.int8)       # -1 not replayed, 0 dropped, 1 ok
        drop_code = np.zeros(n_games, dtype=np.uint8)
        tried_n = np.zeros(n_players, dtype=np.int64)
        want_n = np.minimum(player_total, max_games)
        rounds, shards = [], []
        replay_seconds, replay_moves = 0.0, 0
        for rnd in range(max_rounds):
            want = (position >= tried_n[cand_player]) & (position < want_n[cand_player])
            tried_n = np.maximum(tried_n, want_n)
            new = np.unique(cand_game[want])
            new = new[legal[new] < 0]
            if len(new):
                t_round = time.time()
                tasks = []
                for part in np.unique(g_part[new]):
                    sel = new[g_part[new] == part]
                    sel = sel[np.argsort(g_line[sel], kind="stable")]
                    path = scans[part]["path"]
                    st = os.stat(path)
                    if (st.st_size, st.st_mtime_ns) != (scans[part]["size"], scans[part]["mtime_ns"]):
                        raise RuntimeError(f"{path} changed since the scan")
                    for k in range(0, len(sel), chunk_games):
                        chunk = sel[k:k + chunk_games]
                        shard = str(shard_dir / f"r{rnd}-{len(shards) + len(tasks):07d}.npz")
                        tasks.append((scans[part]["src"], path, g_line[chunk], chunk, g_mvd[chunk], shard,
                                      min_moves, max_moves, max_ha))
                status = Counter()
                done = 0
                finished = []
                for res in pool.imap(replay_task, tasks, ordered=False):
                    with np.load(res["shard"]) as z:
                        games, codes = z["games"], z["status"]
                    legal[games] = (codes == OK).astype(np.int8)
                    drop_code[games] = codes
                    status.update(res["status"])
                    replay_seconds += res["seconds"]
                    replay_moves += res["moves"]
                    finished.append(res["shard"])
                    done += res["games"]
                    if len(finished) % 50 == 0:
                        log(f"[replay r{rnd}] {done:,}/{len(new):,} games {time.time() - t_round:.0f}s", flush=True)
                shards.extend(sorted(finished))  # deterministic entry order whatever the worker count
                rounds.append({"round": rnd, "games_replayed": int(len(new)),
                               "seconds": round(time.time() - t_round, 1),
                               "status": {("ok" if k == OK else REPLAY_STATUS[k]): int(v)
                                          for k, v in sorted(status.items())}})
                log(f"[replay r{rnd}] {json.dumps(rounds[-1])}", flush=True)
            ok_c = (legal[cand_game] == 1) & (position < tried_n[cand_player])
            got = np.bincount(cand_player[ok_c], minlength=n_players)
            want_n = np.minimum(player_total, tried_n + np.maximum(0, max_games - got))
            if (want_n <= tried_n).all():
                break

        # ------------------------------------------------------------ 5. final selection
        ok_c = (legal[cand_game] == 1) & (position < tried_n[cand_player])
        legal_rank = np.cumsum(ok_c) - 1
        legal_rank = legal_rank - np.concatenate(([0], np.cumsum(ok_c)))[block[cand_player]]
        chosen = ok_c & (legal_rank < max_games)
        per_player = np.bincount(cand_player[chosen], minlength=n_players)
        kept_player = per_player >= min_games
        chosen &= kept_player[cand_player]
        names = [f"{src_names[s]}:{h:016x}" for s, h in zip(player_src, player_hash)]
        kept_ids = np.flatnonzero(kept_player)
        sorted_names = sorted(names[i] for i in kept_ids)
        lookup = {nm: i for i, nm in enumerate(sorted_names)}
        store_player = np.full(n_players, -1, dtype=np.int64)
        for i in kept_ids:
            store_player[i] = lookup[names[i]]
        e_game, e_colour, e_player = cand_game[chosen], cand_colour[chosen], store_player[cand_player[chosen]]
        if len(e_game) == 0:
            raise ValueError("no entries survive")

        # map games -> (shard, row among the shard's ok games)
        shard_of = np.full(n_games, -1, dtype=np.int64)
        row_of = np.full(n_games, -1, dtype=np.int64)
        shard_off, shard_nm = [], []
        for k, path in enumerate(shards):
            with np.load(path) as z:
                ok_games = z["ok_games"]
                shard_off.append(z["stone_off"])
                shard_nm.append(z["nmoves"])
            shard_of[ok_games] = k
            row_of[ok_games] = np.arange(len(ok_games))
        if (shard_of[e_game] < 0).any():
            raise AssertionError("chosen game without a replayed record")
        order = np.lexsort((e_colour, row_of[e_game], shard_of[e_game]))
        e_game, e_colour, e_player = e_game[order], e_colour[order], e_player[order]
        e_shard, e_row = shard_of[e_game], row_of[e_game]
        bounds = np.searchsorted(e_shard, np.arange(len(shards) + 1))
        stones = np.empty(len(e_game), dtype=np.int64)
        nm = np.empty(len(e_game), dtype=np.int64)
        for k in range(len(shards)):
            a, b = bounds[k], bounds[k + 1]
            stones[a:b] = np.diff(shard_off[k])[e_row[a:b]]
            nm[a:b] = shard_nm[k][e_row[a:b]]
        first_t = np.where(e_colour == 0, target_first(True), target_first(False))
        n_targets = np.maximum(0, (nm - first_t + 1) // 2)
        if (n_targets <= 0).any():
            raise AssertionError("entry without tutorial windows")

        # ------------------------------------------------------------ 6. write store
        train_dir = partial / "train"
        train_dir.mkdir()
        total_stones, total_targets = int(stones.sum()), int(n_targets.sum())
        mm = {key: np.lib.format.open_memmap(train_dir / f"{key}.npy", mode="w+", dtype=dt, shape=(total_stones,))
              for key, dt in (("point", np.uint16), ("black", bool), ("start", np.int16), ("end", np.int16))}
        tmm = np.lib.format.open_memmap(train_dir / "targets.npy", mode="w+", dtype=np.int16, shape=(total_targets,))
        handles = [None] * len(e_game)
        pos_s, pos_t = 0, 0
        for k, path in enumerate(shards):
            a, b = bounds[k], bounds[k + 1]
            if a == b:
                continue
            rows = e_row[a:b]
            with np.load(path) as z:
                arrays = {key: z[key] for key in ("point", "black", "start", "end", "stone_off", "gid")}
            gather = ranges_index(arrays["stone_off"][rows], stones[a:b])
            for key in ("point", "black", "start", "end"):
                mm[key][pos_s:pos_s + len(gather)] = arrays[key][gather]
            pos_s += len(gather)
            nt = n_targets[a:b]
            tvals = ranges_index(np.zeros(b - a, dtype=np.int64), nt) * 2 + np.repeat(first_t[a:b], nt)
            tmm[pos_t:pos_t + len(tvals)] = tvals.astype(np.int16)
            pos_t += len(tvals)
            gids = arrays["gid"][rows]
            for j in range(b - a):
                g = int(e_game[a + j])
                handles[a + j] = f"{src_names[g_src[g]]}:{gids[j]}:{'BW'[int(e_colour[a + j])]}"
        if pos_s != total_stones or pos_t != total_targets:
            raise AssertionError("store size mismatch")
        for arr in list(mm.values()) + [tmm]:
            arr.flush()
        del mm, tmm
        np.save(train_dir / "stone_offsets.npy", np.concatenate(([0], np.cumsum(stones))).astype(np.int64))
        np.save(train_dir / "target_offsets.npy", np.concatenate(([0], np.cumsum(n_targets))).astype(np.int64))
        np.save(train_dir / "target_black.npy", (e_colour == 0).astype(bool))
        np.save(train_dir / "game_player.npy", e_player.astype(np.int32))
        (train_dir / "games.json").write_text(json.dumps({"handles": handles, "players": sorted_names}))

        # final consistency: the input did not change while we read it
        for r in scans:
            st = os.stat(r["path"])
            if (st.st_size, st.st_mtime_ns) != (r["size"], r["mtime_ns"]):
                raise RuntimeError(f"{r['path']} changed during the build")

        # ------------------------------------------------------------ 7. stats + meta
        unique_store_games = np.unique(e_game)
        e_src = g_src[e_game]
        player_src_arr = np.asarray(player_src)
        for s, name in enumerate(src_names):
            src_players = player_src_arr == s
            replayed = (legal >= 0) & (g_src == s)
            d = per_src[name]
            d["line_status"] = dict(sorted(d["line_status"].items()))
            d["games_replayed"] = int(replayed.sum())
            d["replay_dropped"] = {REPLAY_STATUS[c]: int((replayed & (drop_code == c)).sum())
                                   for c in (OCCUPIED, SUICIDE, KO, NO_WINDOWS)}
            d["players_kept"] = int((kept_player & src_players).sum())
            d["players_dropped_after_replay"] = int((~kept_player & src_players).sum())
            d["entries"] = int((e_src == s).sum())
            d["store_unique_games"] = int((g_src[unique_store_games] == s).sum())
        entries_per_player = np.bincount(e_player, minlength=len(sorted_names))
        avail_kept = np.asarray(available)[kept_ids]
        edges = [min_games, 30, 40, 60, 100, 200, 500, 1000, 5000, np.inf]
        edges = sorted({e for e in edges if e >= min_games})
        stats = {
            "kind": KIND, "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "builder": str(Path(__file__).resolve()),
            "params": {"sources": src_names, "directories": {d: ns for d, (ns, _) in sorted(plan.items())},
                       "min_games": min_games, "max_games": max_games, "seed": seed,
                       "min_moves": min_moves, "max_moves": max_moves, "max_ha": max_ha, "workers": workers,
                       "chunk_games": chunk_games, "drop_overlap": bool(drop_overlap)},
            "totals": {
                "parts": len(scans), "lines": int(sum(d["lines"] for d in per_src.values())),
                "valid_lines": n_games, "unique_valid_games": int(keep.sum()),
                "candidate_players": n_players, "players": len(sorted_names), "entries": int(len(e_game)),
                "unique_games": int(len(unique_store_games)),
                "games_with_both_colours": int(len(e_game) - len(unique_store_games)),
                "entries_black": int((e_colour == 0).sum()), "entries_white": int((e_colour == 1).sum()),
                "windows": total_targets, "stones": total_stones,
                "games_replayed": int((legal >= 0).sum()), "replay_dropped":
                    {REPLAY_STATUS[c]: int(((legal >= 0) & (drop_code == c)).sum())
                     for c in (OCCUPIED, SUICIDE, KO, NO_WINDOWS)},
            },
            "per_source": per_src,
            "per_directory": per_dir,
            "available_games_per_kept_player": histogram(avail_kept, edges),
            "entries_per_player": {str(k): int(v) for k, v in
                                   sorted(Counter(entries_per_player.tolist()).items())},
            "moves_per_store_game": {f"q{q}": float(np.percentile(g_n[unique_store_games], q))
                                     for q in (0, 5, 25, 50, 75, 95, 100)},
            "overlap_competition": overlap,
            "rounds": rounds,
            "replay_cpu_seconds": round(replay_seconds, 1),
            "replay_games_per_cpu_second": round(float((legal >= 0).sum()) / max(replay_seconds, 1e-9), 1),
            "replay_moves_per_cpu_second": round(replay_moves / max(replay_seconds, 1e-9), 1),
            "parts_detail": part_info,
            "seconds": {"scan": round(t_scan - t_start, 1), "total": round(time.time() - t_start, 1)},
        }
        if overlap is not None:
            ov_games = np.isin(g_mvd[e_game], comp_any)
            overlap["store_entries_equal_to_competition_game"] = int(ov_games.sum())
        meta = {"format": FORMAT, "kind": KIND,
                "feature": "tutorial SGFParsePlayerIdentification windows (17x19x19), stored as stone intervals",
                "sources": src_names, "consolidated": str(Path(consolidated).absolute()),
                "train_games": int(len(e_game)), "train_players": len(sorted_names),
                "train_players_kept": len(sorted_names), "train_windows": total_targets,
                "unique_games": int(len(unique_store_games)), "min_games_per_train_player": min_games,
                "max_games_per_train_player": max_games, "seed": seed, "min_moves": min_moves,
                "builder": str(Path(__file__).resolve()),
                "builder_sha256": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
                "max_ha": max_ha, "directories": {d: ns for d, (ns, _) in sorted(plan.items())},
                "parts": [{"dir": p["dir"], "src": p["src"], "name": p["name"], "bytes": p["bytes"]}
                          for p in part_info]}
        shutil.rmtree(shard_dir)
        (partial / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
        stats["seconds"]["total"] = round(time.time() - t_start, 1)
        (partial / "build_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        os.replace(partial, out)
        return stats
    finally:
        pool.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--consolidated", required=True, type=Path, help="directory holding <src>/part-*.jsonl.gz")
    ap.add_argument("--sources", default="all",
                    help="comma-separated directories, DIR=NAMESPACE to merge a directory into another player "
                         "namespace (e.g. fox_ha1=fox), or 'all'")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-games", type=int, default=20)
    ap.add_argument("--max-games", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--min-moves", type=int, default=80)
    ap.add_argument("--max-moves", type=int, default=1500)
    ap.add_argument("--max-ha", type=int, default=0, help="accept 'ha' values 0..MAX_HA (1 = no-komi, no setup stones)")
    ap.add_argument("--chunk-games", type=int, default=4000)
    ap.add_argument("--overlap-csv", nargs="*", type=Path, default=(),
                    help="competition CSVs (sgf_content column); report external games equal to them")
    ap.add_argument("--drop-overlap", action="store_true", help="also drop those games")
    ap.add_argument("--skip-bad-parts", action="store_true", help="skip unreadable parts instead of failing")
    args = ap.parse_args()
    stats = build(args.consolidated, args.sources, args.out, min_games=args.min_games, max_games=args.max_games,
                  seed=args.seed, workers=args.workers, min_moves=args.min_moves, max_moves=args.max_moves, max_ha=args.max_ha,
                  chunk_games=args.chunk_games, overlap_csv=args.overlap_csv, drop_overlap=args.drop_overlap,
                  skip_bad_parts=args.skip_bad_parts)
    print(json.dumps({"totals": stats["totals"], "seconds": stats["seconds"],
                      "replay_games_per_cpu_second": stats["replay_games_per_cpu_second"],
                      "overlap_competition": stats["overlap_competition"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
