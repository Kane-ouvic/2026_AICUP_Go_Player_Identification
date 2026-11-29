"""Audit official training CSVs without materializing game records in memory."""

import csv
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

from sgfmill import sgf

REQUIRED = frozenset({"player_id", "game_id", "rank", "color", "sgf_content"})


def _metadata(content):
    game = sgf.Sgf_game.from_string(content)
    root = game.get_root()
    moves = [node.get_move() for node in game.get_main_sequence()]
    played = [(color, point) for color, point in moves if color is not None]
    setup = root.get_setup_stones()
    return {
        "board_size": str(game.get_size()),
        "handicap": str(game.get_handicap()),
        "komi": str(game.get_komi()),
        "rules": str(root.get("RU")) if root.has_property("RU") else "<missing>",
        "length": len(played),
        "passes": sum(point is None for _, point in played),
        "setup_stones": sum(len(points) for points in setup),
    }


def audit_csvs(paths, database, *, max_rows=None):
    """Return JSON-safe counts. SQLite holds per-player and duplicate indexes on disk.

    ``database`` must be a persistent, caller-selected path (use /work on Nano-4).
    Existing databases are refused to avoid silently mixing audits.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("at least one training CSV is required")
    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows must be positive")
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    if database.exists():
        raise FileExistsError(database)
    con = sqlite3.connect(database)
    try:
        con.executescript("""
        CREATE TABLE players(id TEXT PRIMARY KEY, games INTEGER NOT NULL DEFAULT 0,
                             black INTEGER NOT NULL DEFAULT 0, white INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE player_ranks(id TEXT, rank TEXT, games INTEGER NOT NULL DEFAULT 0,
                                  PRIMARY KEY(id, rank));
        CREATE TABLE game_ids(file TEXT, game_id TEXT, PRIMARY KEY(file, game_id));
        CREATE TABLE sgf_hashes(hash BLOB PRIMARY KEY, first_player TEXT NOT NULL,
                                first_color TEXT NOT NULL,
                                cross_player INTEGER NOT NULL DEFAULT 0,
                                cross_color INTEGER NOT NULL DEFAULT 0);
        """)
        counts = Counter()
        ranks, colors, boards, handicap, komi, rules = (Counter() for _ in range(6))
        lengths = Counter()
        passes = 0
        setup_stones = 0
        examples = []
        for path in paths:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                missing = REQUIRED - set(reader.fieldnames or [])
                if missing:
                    raise ValueError(f"{path}: missing required columns {sorted(missing)}")
                if len(reader.fieldnames) != len(set(reader.fieldnames)):
                    raise ValueError(f"{path}: duplicate CSV column names")
                for line, row in enumerate(reader, start=2):
                    if max_rows is not None and counts["rows"] >= max_rows:
                        break
                    if None in row:
                        raise ValueError(f"{path}:{line}: extra CSV fields")
                    for field in REQUIRED:
                        if row[field] is None or not row[field].strip():
                            raise ValueError(f"{path}:{line}: empty {field}")
                    color = row["color"].upper()
                    if color not in ("B", "W"):
                        raise ValueError(f"{path}:{line}: invalid color {row['color']!r}")
                    player, rank, game_id = row["player_id"], row["rank"], row["game_id"]
                    counts["rows"] += 1
                    ranks[rank] += 1
                    colors[color] += 1
                    con.execute("INSERT INTO players(id,games,black,white) VALUES(?,1,?,?) "
                                "ON CONFLICT(id) DO UPDATE SET games=games+1,black=black+excluded.black,white=white+excluded.white",
                                (player, int(color == "B"), int(color == "W")))
                    con.execute("INSERT INTO player_ranks(id,rank,games) VALUES(?,?,1) "
                                "ON CONFLICT(id,rank) DO UPDATE SET games=games+1", (player, rank))
                    cur = con.execute("INSERT OR IGNORE INTO game_ids(file,game_id) VALUES(?,?)", (str(path.resolve()), game_id))
                    counts["duplicate_game_ids_within_file"] += cur.rowcount == 0
                    digest = hashlib.sha256(row["sgf_content"].encode("utf-8")).digest()
                    cur = con.execute("INSERT OR IGNORE INTO sgf_hashes(hash,first_player,first_color) VALUES(?,?,?)",
                                      (digest, player, color))
                    counts["duplicate_sgf_exact"] += cur.rowcount == 0
                    if cur.rowcount == 0:
                        con.execute("UPDATE sgf_hashes SET "
                                    "cross_player = cross_player OR first_player != ?, "
                                    "cross_color = cross_color OR first_color != ? WHERE hash = ?",
                                    (player, color, digest))
                    try:
                        meta = _metadata(row["sgf_content"])
                    except Exception as exc:
                        counts["sgf_parse_errors"] += 1
                        if len(examples) < 5:
                            examples.append({"file": path.name, "line": line, "error": str(exc)[:200]})
                        continue
                    boards[meta["board_size"]] += 1
                    handicap[meta["handicap"]] += 1
                    komi[meta["komi"]] += 1
                    rules[meta["rules"]] += 1
                    lengths[meta["length"]] += 1
                    passes += meta["passes"]
                    setup_stones += meta["setup_stones"]
                    counts["games_with_passes"] += meta["passes"] > 0
                    counts["games_with_setup_stones"] += meta["setup_stones"] > 0
                    counts["tutorial_baseline_structural_mismatch"] += (
                        meta["board_size"] != "19" or meta["setup_stones"] > 0
                        or meta["handicap"] not in ("0", "None")
                    )
                    if counts["rows"] % 1000 == 0:
                        con.commit()
            counts["files"] += 1
            if max_rows is not None and counts["rows"] >= max_rows:
                break
        con.commit()
        n_players = con.execute("SELECT COUNT(*) FROM players").fetchone()[0]
        cross_rank = con.execute("SELECT COUNT(*) FROM (SELECT id FROM player_ranks GROUP BY id HAVING COUNT(*)>1)").fetchone()[0]
        per_player = dict(con.execute("SELECT games,COUNT(*) FROM players GROUP BY games ORDER BY games"))
        both_colors = con.execute("SELECT COUNT(*) FROM players WHERE black>0 AND white>0").fetchone()[0]
        shared_player, shared_color = con.execute(
            "SELECT COALESCE(SUM(cross_player),0),COALESCE(SUM(cross_color),0) FROM sgf_hashes"
        ).fetchone()
        return {
            "source_files": [str(p) for p in paths],
            "coverage": {"mode": "prefix_limited_partial" if max_rows is not None else "full",
                         "max_rows": max_rows},
            "counts": dict(counts),
            "players": n_players, "games_per_player_histogram": {str(k): v for k, v in per_player.items()},
            "players_cross_rank": cross_rank, "players_both_colors": both_colors,
            "rank": dict(ranks), "color": dict(colors), "board_size": dict(boards),
            "handicap": dict(handicap), "komi": dict(komi), "rules": dict(rules),
            "game_length_histogram": {str(k): v for k, v in sorted(lengths.items())},
            "pass_moves": passes, "setup_stones": setup_stones,
            "exact_sgf_hashes_across_player_ids": shared_player,
            "exact_sgf_hashes_across_colors": shared_color,
            "parse_error_examples": examples,
            "duplicate_semantics": "game_id is checked within each source file; SGF hash is exact UTF-8 content across all files",
        }
    finally:
        con.close()


def write_report(report, path):
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
