"""Metadata-insensitive, dihedral-canonical SGF overlap audit for player splits."""

import csv
import hashlib
import json
import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from sgfmill import sgf


def move_fingerprints(content):
    """Return exact-board and eight-symmetry canonical SHA-256 move hashes.

    Move color and order are preserved; SGF comments, clocks and player tags are not.
    Setup stones are refused rather than silently omitted from game identity.
    """
    game = sgf.Sgf_game.from_string(content)
    size = game.get_size()
    if not 1 <= size <= 52:
        raise ValueError(f"unsupported board size {size}")
    sequence = game.get_main_sequence()
    if any(any(node.get_setup_stones()) for node in sequence):
        raise ValueError("setup stones require an extended fingerprint")
    moves = [node.get_move() for node in sequence]
    played = [(color, point) for color, point in moves if color is not None]
    if not played:
        raise ValueError("empty game has no identifying move sequence")

    def encode(transform):
        payload = bytearray((size,))
        for color, point in played:
            if color not in ("b", "w"):
                raise ValueError(f"invalid move color {color!r}")
            payload.append(1 if color == "b" else 2)
            if point is None:
                payload.extend((255, 255))
            else:
                row, col = point
                if not (0 <= row < size and 0 <= col < size):
                    raise ValueError("move outside board")
                row, col = transform(row, col)
                payload.extend((row, col))
        return bytes(payload)

    transforms = (
        lambda r, c: (r, c),
        lambda r, c: (c, size - 1 - r),
        lambda r, c: (size - 1 - r, size - 1 - c),
        lambda r, c: (size - 1 - c, r),
        lambda r, c: (r, size - 1 - c),
        lambda r, c: (size - 1 - r, c),
        lambda r, c: (c, r),
        lambda r, c: (size - 1 - c, size - 1 - r),
    )
    exact = encode(transforms[0])
    canonical = min(encode(t) for t in transforms)
    return hashlib.sha256(exact).digest(), hashlib.sha256(canonical).digest()


def audit_normalized_overlap(paths, index_database, output_database):
    """Stream audited CSV rows, bind to the frozen index, and count split overlaps.

    Invalid game identities are counted as rejects, never interpreted as no overlap.
    The final DB path appears only after the full audit has completed.
    """
    paths = [Path(p).absolute() for p in paths]
    index_database, output_database = Path(index_database).absolute(), Path(output_database)
    if not paths or len({p.name for p in paths}) != len(paths):
        raise ValueError("supply unique CSV basenames")
    if output_database.exists():
        raise FileExistsError(output_database)
    partial = output_database.with_name(output_database.name + ".partial")
    output_database.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create prevents accidental concurrent writers or partial reuse.
    descriptor = os.open(partial, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    with closing(sqlite3.connect(index_database.as_uri() + "?mode=ro", uri=True)) as source, \
         closing(sqlite3.connect(partial)) as con:
        expected_files = {name for (name,) in source.execute("SELECT DISTINCT file FROM games")}
        if {p.name for p in paths} != expected_files:
            raise ValueError("CSV files differ from frozen index")
        con.execute("CREATE TABLE fingerprints (file TEXT, ordinal INTEGER, player_id TEXT, split TEXT, normalized BLOB, dihedral BLOB, PRIMARY KEY(file,ordinal))")
        con.execute("CREATE TABLE rejects (file TEXT, ordinal INTEGER, reason TEXT, PRIMARY KEY(file,ordinal))")
        rows = 0
        reject_reasons = Counter()
        csv.field_size_limit(10_000_000)
        for path in sorted(paths):
            indexed = iter(source.execute("SELECT ordinal,player_id,split,sgf_sha256 FROM games WHERE file=? ORDER BY ordinal", (path.name,)))
            with path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                if not {"player_id", "sgf_content"} <= set(reader.fieldnames or []):
                    raise ValueError(f"missing required columns: {path.name}")
                batch = []
                for ordinal, row in enumerate(reader, 1):
                    expected = next(indexed, None)
                    content = row.get("sgf_content")
                    if content is None or row.get("player_id") is None or expected is None or expected[:2] != (ordinal, row["player_id"]) or hashlib.sha256(content.encode()).digest() != expected[3]:
                        raise ValueError(f"CSV/index mismatch: {path.name}:{ordinal}")
                    if expected[2] not in ("train", "val"):
                        raise ValueError(f"invalid indexed split: {path.name}:{ordinal}")
                    try:
                        normalized, dihedral = move_fingerprints(content)
                    except Exception as exc:
                        reason = type(exc).__name__
                        con.execute("INSERT INTO rejects VALUES (?,?,?)", (path.name, ordinal, reason))
                        reject_reasons[reason] += 1
                    else:
                        batch.append((path.name, ordinal, row["player_id"], expected[2], normalized, dihedral))
                    rows += 1
                    if len(batch) >= 5000:
                        con.executemany("INSERT INTO fingerprints VALUES (?,?,?,?,?,?)", batch)
                        con.commit()
                        batch.clear()
                    elif rows % 5000 == 0:
                        con.commit()
                if next(indexed, None) is not None:
                    raise ValueError(f"index has extra rows: {path.name}")
                if batch:
                    con.executemany("INSERT INTO fingerprints VALUES (?,?,?,?,?,?)", batch)
                    con.commit()
        con.execute("CREATE INDEX normalized_hash ON fingerprints(normalized)")
        con.execute("CREATE INDEX dihedral_hash ON fingerprints(dihedral)")
        result = {"rows": rows, "files": len(paths), "rejected_rows": sum(reject_reasons.values()),
                  "reject_reasons": dict(reject_reasons),
                  "fingerprint_definition": "board size + ordered colored main-line moves including passes; ignore SGF metadata; dihedral allows eight board symmetries; reject setup stones and empty games"}
        for column in ("normalized", "dihedral"):
            cross, duplicates = con.execute(f"""
                SELECT COALESCE(SUM(CASE WHEN splits>1 THEN 1 ELSE 0 END),0),
                       COALESCE(SUM(n-1),0) FROM (
                    SELECT COUNT(*) n, COUNT(DISTINCT split) splits FROM fingerprints
                    GROUP BY {column} HAVING COUNT(*)>1)
            """).fetchone()
            result[f"cross_split_{column}_hashes"] = cross
            result[f"duplicate_{column}_rows"] = duplicates
        result["leakage_gate_passed"] = result["rejected_rows"] == 0 and result["cross_split_dihedral_hashes"] == 0
        con.commit()
    os.replace(partial, output_database)
    return result


def write_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("x") as handle:
        handle.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    os.replace(partial, path)
