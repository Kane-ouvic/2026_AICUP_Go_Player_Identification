"""Private, player-disjoint index and deterministic contest-style episode manifests."""

import csv
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

from .validation import sample_episode, split_players

REQUIRED = frozenset({"player_id", "game_id", "rank", "color", "sgf_content"})


def build_index(paths, database, manifest_dir, *, audit_report, seed=42,
                n_way=400, support_games=100):
    paths = [Path(p).absolute() for p in paths]
    database, manifest_dir = Path(database), Path(manifest_dir)
    if not paths or len(set(paths)) != len(paths) or len({p.name for p in paths}) != len(paths):
        raise ValueError("supply CSVs with unique paths and basenames")
    csv.field_size_limit(10_000_000)
    if database.exists() or manifest_dir.exists():
        raise FileExistsError("index database and manifest directory must be new")
    audit = json.loads(Path(audit_report).read_text())
    if audit["coverage"]["mode"] != "full":
        raise ValueError("official data audit must have full coverage")
    if {str(p) for p in paths} != set(audit["source_files"]):
        raise ValueError("index inputs differ from audited files")
    if audit["counts"].get("sgf_parse_errors", 0) or audit["exact_sgf_hashes_across_player_ids"]:
        raise ValueError("official audit has parsing or cross-player duplicate errors")

    database.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(database)
    try:
        con.executescript("""
        CREATE TABLE games (
          file TEXT NOT NULL, ordinal INTEGER NOT NULL, player_id TEXT NOT NULL,
          rank TEXT NOT NULL, color TEXT NOT NULL, game_id TEXT NOT NULL,
          sgf_sha256 BLOB NOT NULL, split TEXT,
          PRIMARY KEY(file, ordinal));
        CREATE TABLE players (
          player_id TEXT PRIMARY KEY, rank TEXT NOT NULL, games INTEGER NOT NULL,
          split TEXT NOT NULL);
        """)
        counts, player_counts, ranks = Counter(), Counter(), {}
        for path in paths:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                if REQUIRED - set(reader.fieldnames or []) or len(reader.fieldnames) != len(set(reader.fieldnames)):
                    raise ValueError(f"invalid CSV header: {path}")
                batch = []
                for ordinal, row in enumerate(reader, 1):
                    if None in row or any(not row.get(key) or not row[key].strip() for key in REQUIRED):
                        raise ValueError(f"invalid row: {path}:{reader.line_num}")
                    if any(row[key] != row[key].strip() for key in ("player_id", "game_id", "rank", "color")):
                        raise ValueError(f"whitespace in identifier: {path}:{reader.line_num}")
                    player, rank, color = row["player_id"], row["rank"], row["color"].upper()
                    if color not in ("B", "W") or (player in ranks and ranks[player] != rank):
                        raise ValueError(f"invalid color or cross-rank player: {path}:{ordinal}")
                    ranks[player] = rank
                    digest = hashlib.sha256(row["sgf_content"].encode("utf-8")).digest()
                    batch.append((path.name, ordinal, player, rank, color, row["game_id"], digest))
                    player_counts[player] += 1
                    counts["rows"] += 1
                    if len(batch) >= 5000:
                        con.executemany("INSERT INTO games(file,ordinal,player_id,rank,color,game_id,sgf_sha256) VALUES(?,?,?,?,?,?,?)", batch)
                        con.commit()
                        batch.clear()
                if batch:
                    con.executemany("INSERT INTO games(file,ordinal,player_id,rank,color,game_id,sgf_sha256) VALUES(?,?,?,?,?,?,?)", batch)
                    con.commit()
                counts["files"] += 1
        if counts["rows"] != audit["counts"]["rows"] or len(player_counts) != audit["players"]:
            raise ValueError("index totals differ from official audit")
        train, val = split_players(player_counts, seed=seed)
        partitions = {p: "train" for p in train} | {p: "val" for p in val}
        con.executemany("INSERT INTO players VALUES(?,?,?,?)",
                        ((p, ranks[p], player_counts[p], partitions[p]) for p in sorted(player_counts)))
        con.execute("UPDATE games SET split=(SELECT split FROM players WHERE players.player_id=games.player_id)")
        con.execute("CREATE INDEX games_player ON games(player_id)")
        con.execute("CREATE INDEX games_hash ON games(sgf_sha256)")
        con.commit()
        cross_split = con.execute("""
            SELECT COUNT(*) FROM (
              SELECT sgf_sha256 FROM games GROUP BY sgf_sha256
              HAVING MIN(split) != MAX(split))
        """).fetchone()[0]
        duplicate_rows = con.execute("""
            SELECT COALESCE(SUM(n - 1), 0) FROM (
              SELECT COUNT(*) AS n FROM games GROUP BY sgf_sha256 HAVING n > 1)
        """).fetchone()[0]
        if cross_split or duplicate_rows != audit["counts"]["duplicate_sgf_exact"]:
            raise ValueError("exact SGF fingerprint gate failed")
        val_games = {}
        for file, ordinal, player in con.execute("""
            SELECT file,ordinal,player_id FROM games WHERE split='val' ORDER BY player_id,file,ordinal
        """):
            val_games.setdefault(player, []).append(f"{file}:{ordinal}")
        required_games = support_games + 20
        eligible = sum(len(games) >= required_games for games in val_games.values())
        if eligible < n_way:
            raise ValueError(f"only {eligible} val players have >={required_games} games; cannot form strict {n_way}-way episode")
        manifest_dir.mkdir(parents=True)
        manifests = []
        manifest_sha256 = {}
        paired_candidates = paired_support = None
        # A fixed 400-player candidate pool and support set across question sizes
        # makes the four query-length comparisons paired rather than confounded.
        strict_games = {p: games for p, games in val_games.items() if len(games) >= required_games}
        for query_games in (5, 10, 15, 20):
            episode = sample_episode(strict_games, n_way=n_way, support_games=support_games,
                                     query_games=query_games, seed=seed)
            if any(len(games) != support_games for games in episode.support.values()):
                raise AssertionError("strict support episode contracted")
            if paired_candidates is None:
                paired_candidates, paired_support = episode.candidates, episode.support
            elif episode.candidates != paired_candidates or episode.support != paired_support:
                raise AssertionError("question-size episodes are not paired")
            for question in episode.questions:
                if set(question.game_ids) & set(episode.support[question.player_id]):
                    raise AssertionError("support/query game overlap")
            payload = {
                "seed": seed, "n_way": n_way, "support_games": support_games,
                "query_games": query_games, "candidates": list(episode.candidates),
                "support": {p: list(g) for p, g in episode.support.items()},
                "questions": [{"player_id": q.player_id, "game_ids": list(q.game_ids)}
                              for q in episode.questions],
            }
            name = f"episode-seed{seed}-{n_way}way-q{query_games}.json"
            contents = json.dumps(payload, sort_keys=True) + "\n"
            (manifest_dir / name).write_text(contents)
            manifest_sha256[name] = hashlib.sha256(contents.encode()).hexdigest()
            manifests.append(name)
        rank_splits = {split: dict(Counter(ranks[p] for p in members))
                       for split, members in (("train", train), ("val", val))}
        rank_splits["val_strict_eligible"] = dict(Counter(
            ranks[p] for p, games in val_games.items() if len(games) >= required_games))
        return {
            "source_audit": str(audit_report), "seed": seed,
            "rows": counts["rows"], "files": counts["files"],
            "players": len(player_counts), "meta_train_players": len(train),
            "meta_val_players": len(val), "meta_val_strict_eligible_players": eligible,
            "strict_minimum_games": required_games,
            "duplicate_exact_sgf_rows": duplicate_rows,
            "cross_split_exact_sgf_hashes": cross_split,
            "episode_manifests": manifests, "episode_manifest_sha256": manifest_sha256,
            "player_rank_distribution": rank_splits,
            "validation_population_caveat": f"strict {required_games}-game eligibility selects prolific players; not representative of all test candidates",
            "selection_gate": f"{n_way}-way; {support_games} support games; 5/10/15/20 held-out query games; exact SGF disjoint",
        }
    finally:
        con.close()
