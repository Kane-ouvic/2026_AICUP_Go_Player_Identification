#!/usr/bin/env python3
"""Task-1 reopen-day predictor: one call from official files to a checked CSV + receipt.

Steps (all inside one Slurm job; nothing here logs in, downloads or uploads):
  1. optional archive: sha256, safe extraction into a new empty directory
  2. discovery by CSV header (file names may change): candidates, queries
     (wide sgf_k/color_k or long), sample submission; README/docs are copied
  3. pool pairing: shared ID prefix (pub_/priv_ ...), else file-name tokens,
     else a single candidates/queries pair, else BLOCKED (``--pool-map`` overrides)
  4. per-game parse + gates (SZ, HD, setup stones, colours, passes) in a process
     pool, the frozen replay for every game; ``schema.json`` is written before any
     GPU work, with ``differences_from_old``
  5. embedding with the recipe's checkpoints and dihedral symmetries
  6. ranking with a rule that never assumes one question per candidate
  7. CSV in the sample submission's question order and top-K width
  8. generalized checker (+ the frozen 11/04 checker when the schema is the old one)
  9. receipt.json with input/code/checkpoint/output sha256, config and wall time

Legacy recipe (``"mode": "legacy"``) reproduces the 11/04 adapter outputs
(four variants) with the frozen ranking functions, for byte-for-byte regression.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np  # noqa: E402

import t1core  # noqa: E402
import t1rank  # noqa: E402

csv.field_size_limit(50_000_000)

OLD_SCHEMA = {
    "pools": ["priv", "pub"],
    "questions_per_pool": {"priv": 400, "pub": 400},
    "candidates_per_pool": {"priv": 400, "pub": 400},
    "games_per_candidate": [100],
    "num_games_histogram": {"10": 200, "15": 200, "20": 200, "5": 200},
    "max_sgf_column": 20,
    "query_layout": "wide",
    "top_k": 5,
    "target_colors": ["B"],
    "hd_values": ["0", "1"],
    "board_sizes": [19],
    "setup_games": 0,
    "pass_moves": 0,
    "square_pools": True,
}
CANDIDATE_COLUMNS = ("game_id", "player_id", "sgf_content", "color")
DEFAULT_COLOR = None  # set only by --default-color (human read the official README)
ROLE_WORDS = {"player", "identification", "candidates", "candidate", "test", "tests", "query",
              "queries", "questions", "question", "csv", "data", "set"}


class Blocked(RuntimeError):
    def __init__(self, status, detail):
        super().__init__(f"{status}: {detail}")
        self.status, self.detail = status, detail


def log(*args, **kwargs):
    kwargs.setdefault("flush", True)
    print("[reopen]", *args, **kwargs)


# =========================================================================== archive
def safe_extract(archive: Path, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=False)
    members = 0
    root = dest.resolve()

    def check(name):
        if name.startswith("/") or name.startswith("\\") or re.match(r"^[A-Za-z]:", name):
            raise Blocked("BLOCKED_UNSAFE_ARCHIVE", f"absolute member path {name!r}")
        target = (dest / name).resolve()
        if root != target and root not in target.parents:
            raise Blocked("BLOCKED_UNSAFE_ARCHIVE", f"member escapes destination {name!r}")

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                check(info.filename)
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise Blocked("BLOCKED_UNSAFE_ARCHIVE", f"symlink member {info.filename!r}")
            for info in zf.infolist():
                zf.extract(info, dest)
                members += 1
        kind = "zip"
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            for info in tf.getmembers():
                check(info.name)
                if not (info.isfile() or info.isdir()):
                    raise Blocked("BLOCKED_UNSAFE_ARCHIVE", f"non-regular member {info.name!r}")
            for info in tf.getmembers():
                tf.extract(info, dest)
                members += 1
        kind = "tar"
    else:
        raise Blocked("BLOCKED_ARCHIVE_FORMAT", f"{archive} is neither zip nor tar")
    return {"kind": kind, "members": members, "dest": str(dest)}


# =========================================================================== discovery
def read_header(path: Path):
    with path.open("rb") as raw:
        head = raw.read(1 << 16)
    bom = head.startswith(b"\xef\xbb\xbf")
    first_line_end = head.find(b"\n")
    crlf = first_line_end > 0 and head[first_line_end - 1:first_line_end] == b"\r"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        try:
            header = next(csv.reader(handle))
        except StopIteration:
            header = []
    return [h.strip() for h in header], {"bom": bom, "crlf": crlf}


def classify(header):
    cols = set(header)
    if {"game_id", "player_id", "sgf_content"} <= cols:
        return "candidates"
    if header and header[0] == "question_id" and len(header) > 1 and all(
            re.fullmatch(r"top_\d+", h) for h in header[1:]):
        idx = [int(h.split("_")[1]) for h in header[1:]]
        return "sample" if idx == list(range(1, len(idx) + 1)) else "unknown"
    if "question_id" in cols and any(re.fullmatch(r"sgf_\d+", h) for h in header):
        return "queries_wide"
    if {"question_id", "sgf_content"} <= cols:
        return "queries_long"
    return "unknown"


def discover_files(test_dir: Path):
    files = []
    docs = []
    for path in sorted(test_dir.rglob("*")):
        rel = path.relative_to(test_dir)
        if any(part.startswith(".") or part == "__MACOSX" for part in rel.parts) or not path.is_file():
            continue
        if path.suffix.lower() == ".csv":
            header, style = read_header(path)
            files.append({"path": path, "rel": str(rel), "role": classify(header), "header": header,
                          "style": style})
        elif path.suffix.lower() in (".md", ".txt", ".pdf", ".json", ".html"):
            docs.append(path)
    return files, docs


def prefix_of(identifier: str) -> str:
    return identifier.split("_", 1)[0] if "_" in identifier else ""


def name_tokens(rel: str):
    stem = Path(rel).stem.lower()
    return tuple(t for t in re.split(r"[^a-z0-9]+", stem) if t and t not in ROLE_WORDS)


def read_candidates(path: Path):
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        reader.fieldnames = [h.strip() for h in reader.fieldnames]
        for line, row in enumerate(reader, start=2):
            gid = (row.get("game_id") or "").strip()
            pid = (row.get("player_id") or "").strip()
            sgf_text = row.get("sgf_content") or ""
            color = (row.get("color") or DEFAULT_COLOR or "").strip()
            if not gid or not pid:
                raise Blocked("BLOCKED_SCHEMA", f"{path.name}:{line}: empty game_id/player_id")
            if color.upper() not in ("B", "W"):
                raise Blocked("BLOCKED_SCHEMA", f"{path.name}:{line}: colour must be B/W")
            if not sgf_text.strip():
                raise Blocked("BLOCKED_SCHEMA", f"{path.name}:{line}: empty sgf_content")
            rows.append((gid, pid, sgf_text, color.upper()))
    return rows


def read_queries_wide(path: Path, header):
    sgf_cols = sorted((int(h.split("_")[1]) for h in header if re.fullmatch(r"sgf_\d+", h)))
    if sgf_cols != list(range(1, len(sgf_cols) + 1)):
        raise Blocked("BLOCKED_SCHEMA", f"{path.name}: sgf_k columns are not contiguous")
    width = len(sgf_cols)
    has_num = "num_games" in header
    has_color = all(f"color_{i}" in header for i in range(1, width + 1))
    if not has_color and DEFAULT_COLOR is None:
        raise Blocked("BLOCKED_SCHEMA", f"{path.name}: color_k columns missing (target side unknown); "
                      "rerun with --default-color only if the official README states the side")
    out = []
    inferred = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        reader.fieldnames = [h.strip() for h in reader.fieldnames]
        for line, row in enumerate(reader, start=2):
            qid = (row.get("question_id") or "").strip()
            if not qid:
                raise Blocked("BLOCKED_SCHEMA", f"{path.name}:{line}: empty question_id")
            filled = [bool((row.get(f"sgf_{i}") or "").strip()) for i in range(1, width + 1)]
            n_filled = sum(filled)
            if has_num:
                try:
                    n = int((row.get("num_games") or "").strip())
                except ValueError:
                    raise Blocked("BLOCKED_SCHEMA", f"{path.name}:{line}: bad num_games") from None
            else:
                n = n_filled
                inferred += 1
            if n < 1 or n > width or filled[:n] != [True] * n or any(filled[n:]):
                raise Blocked("BLOCKED_SCHEMA",
                              f"{path.name}:{line}: num_games={n} inconsistent with filled sgf columns")
            games = []
            for i in range(1, n + 1):
                color = (row.get(f"color_{i}") or (DEFAULT_COLOR if not has_color else "") or "").strip().upper()
                if color not in ("B", "W"):
                    raise Blocked("BLOCKED_SCHEMA", f"{path.name}:{line}: color_{i} must be B/W")
                games.append((row[f"sgf_{i}"], color))
            for i in range(n + 1, width + 1):
                if (row.get(f"color_{i}") or "").strip():
                    raise Blocked("BLOCKED_SCHEMA", f"{path.name}:{line}: padding color_{i} not empty")
            out.append((qid, games))
    return out, {"layout": "wide", "max_sgf_column": width, "num_games_column": has_num,
                 "num_games_inferred_rows": inferred}


def read_queries_long(path: Path, header):
    if "color" not in header and DEFAULT_COLOR is None:
        raise Blocked("BLOCKED_SCHEMA", f"{path.name}: long query file lacks color")
    grouped = {}
    order = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        reader.fieldnames = [h.strip() for h in reader.fieldnames]
        for line, row in enumerate(reader, start=2):
            qid = (row.get("question_id") or "").strip()
            sgf_text = row.get("sgf_content") or ""
            color = (row.get("color") or DEFAULT_COLOR or "").strip().upper()
            if not qid or not sgf_text.strip() or color not in ("B", "W"):
                raise Blocked("BLOCKED_SCHEMA", f"{path.name}:{line}: bad long query row")
            if qid not in grouped:
                grouped[qid] = []
                order.append(qid)
            grouped[qid].append((sgf_text, color))
    return [(q, grouped[q]) for q in order], {"layout": "long", "max_sgf_column": None,
                                              "num_games_column": False}


def read_sample(path: Path, header):
    qids = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            if not row:
                continue
            qids.append(row[0].strip())
    return {"header": header, "top_k": len(header) - 1, "qids": qids}


def pair_pools(cand_files, query_files, pool_map=None):
    """Return {pool: {"candidates": [rows], "queries": [rows], "sources": {...}}}."""
    loaded_c = {f["rel"]: read_candidates(f["path"]) for f in cand_files}
    loaded_q = {}
    layouts = {}
    for f in query_files:
        if f["role"] == "queries_wide":
            loaded_q[f["rel"]], layouts[f["rel"]] = read_queries_wide(f["path"], f["header"])
        else:
            loaded_q[f["rel"]], layouts[f["rel"]] = read_queries_long(f["path"], f["header"])

    def assemble(mapping, method):
        pools = {}
        for pool, spec in mapping.items():
            cands = [r for rel in spec["candidates"] for r in loaded_c[rel]
                     if spec.get("prefix") is None or prefix_of(r[1]) == spec["prefix"]]
            ques = [q for rel in spec["queries"] for q in loaded_q[rel]
                    if spec.get("prefix") is None or prefix_of(q[0]) == spec["prefix"]]
            if not cands or not ques:
                raise Blocked("BLOCKED_POOL_PAIRING", f"pool {pool} has no candidates or questions")
            pools[pool] = {"candidates": cands, "queries": ques,
                           "sources": {"candidates": list(spec["candidates"]),
                                       "queries": list(spec["queries"]), "prefix": spec.get("prefix")},
                           "layouts": {rel: layouts[rel] for rel in spec["queries"]}}
        return pools, method

    if pool_map:
        return assemble(pool_map, "explicit_pool_map")

    c_prefix = {rel: Counter(prefix_of(r[1]) for r in rows) for rel, rows in loaded_c.items()}
    q_prefix = {rel: Counter(prefix_of(q[0]) for q in rows) for rel, rows in loaded_q.items()}
    all_c = set().union(*[set(c) for c in c_prefix.values()]) if c_prefix else set()
    all_q = set().union(*[set(c) for c in q_prefix.values()]) if q_prefix else set()
    if all_c and all_c == all_q and "" not in all_c:
        mapping = {p: {"candidates": [rel for rel, c in c_prefix.items() if p in c],
                       "queries": [rel for rel, c in q_prefix.items() if p in c], "prefix": p}
                   for p in sorted(all_c)}
        return assemble(mapping, "id_prefix")
    c_tok = {rel: name_tokens(rel) for rel in loaded_c}
    q_tok = {rel: name_tokens(rel) for rel in loaded_q}
    if (len(set(c_tok.values())) == len(c_tok) and len(set(q_tok.values())) == len(q_tok)
            and set(c_tok.values()) == set(q_tok.values()) and len(c_tok) > 1):
        inv_q = {v: k for k, v in q_tok.items()}
        mapping = {"_".join(tok) or "pool": {"candidates": [rel], "queries": [inv_q[tok]], "prefix": None}
                   for rel, tok in c_tok.items()}
        return assemble(mapping, "file_name_tokens")
    if len(loaded_c) == 1 and len(loaded_q) == 1:
        mapping = {"pool": {"candidates": list(loaded_c), "queries": list(loaded_q), "prefix": None}}
        return assemble(mapping, "single_pair")
    raise Blocked("BLOCKED_POOL_PAIRING",
                  f"cannot pair candidates {sorted(loaded_c)} with queries {sorted(loaded_q)}; "
                  "pass --pool-map")


# =========================================================================== per-game work
def game_worker(job):
    """(key, sgf, color, policy) -> (key, record, error, has_setup, facts)."""
    key, content, color, policy = job
    try:
        facts = t1core.inspect_root(content)
    except Exception as exc:  # noqa: BLE001
        size = re.search(r"SZ\[\s*(\d+)", content or "")
        if size and size.group(1) != "19":
            return key, None, "size_not_19", False, None
        return key, None, f"parse:{type(exc).__name__}", False, None
    compact = (facts["size"], facts["hd"], facts["ha"], facts["km"],
               facts["root_setup"].get("AB", 0), facts["root_setup"].get("AW", 0),
               facts["root_setup"].get("AE", 0), facts["nonroot_setup"], facts["moves"],
               facts["passes"], facts["first_mover"])
    if facts["size"] != 19:
        return key, None, "size_not_19", False, compact
    if facts["nonroot_setup"]:
        return key, None, "nonroot_setup", False, compact
    has_ab_aw = bool(facts["root_setup"].get("AB") or facts["root_setup"].get("AW"))
    if facts["root_setup"].get("AE"):
        return key, None, "ae_setup", False, compact
    if policy == "strict":
        if facts["hd"] not in ("0", "1") or has_ab_aw or facts["ha"] is not None:
            return key, None, "strict_gate", False, compact
    mode = "setup" if has_ab_aw else "legacy"
    k, record, error, has_setup = t1core.replay_job((key, content, color, mode))
    return k, record, error, has_setup, compact


def run_games(jobs, workers):
    if workers > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(workers) as pool:
            return pool.map(game_worker, jobs, chunksize=64)
    return [game_worker(j) for j in jobs]


def facts_summary(results):
    hist = defaultdict(Counter)
    for _key, _rec, error, has_setup, facts in results:
        if error:
            hist["errors"][error] += 1
        if facts is None:
            continue
        size, hd, ha, km, ab, aw, ae, nonroot, moves, passes, first = facts
        hist["board_size"][str(size)] += 1
        hist["hd"][str(hd)] += 1
        hist["ha"][str(ha)] += 1
        hist["km"][str(km)] += 1
        hist["setup"]["root_AB_games"] += int(ab > 0)
        hist["setup"]["root_AW_games"] += int(aw > 0)
        hist["setup"]["root_AE_games"] += int(ae > 0)
        hist["setup"]["nonroot_setup_games"] += int(nonroot > 0)
        hist["setup"]["placed_setup_games"] += int(bool(has_setup))
        hist["passes"]["games_with_passes"] += int(passes > 0)
        hist["passes"]["pass_moves"] += int(passes)
        hist["first_mover"][str(first)] += 1
        bucket = "0" if moves == 0 else "1-49" if moves < 50 else "50-149" if moves < 150 else \
            "150-299" if moves < 300 else "300+"
        hist["move_count"][bucket] += 1
    return {k: dict(sorted(v.items())) for k, v in hist.items()}


# =========================================================================== ranking
def legacy_rank(pool, emb, ok_index, tau):
    """Frozen 11/04 semantics: prototype + rank_pool (cosine/centered/sinkhorn/hungarian)."""
    from go_stage2.episodes import prototype
    raise SystemExit('recipe mode "legacy" needs the adapter of 2026-11-04, which is not part of this repository; use "mode": "recipe"')

    cands, ques = pool["candidates"], pool["queries"]
    vectors = emb["sym0"]
    by_player = {}
    for j, (gid, pid, _s, _c) in enumerate(cands):
        if ok_index[j]:
            by_player.setdefault(pid, []).append(np.asarray(vectors[j], dtype=np.float32))
    names = sorted({pid for _g, pid, _s, _c in cands})
    missing = [p for p in names if p not in by_player]
    if missing:
        raise Blocked("BLOCKED_EMPTY_CANDIDATE", f"{len(missing)} candidates without usable games")
    centroids = np.stack([prototype(np.stack(by_player[p])) for p in names])
    query_vectors = []
    offset = len(cands)
    for qid, games in ques:
        vecs = [np.asarray(vectors[offset + i], dtype=np.float32) for i in range(len(games))
                if ok_index[offset + i]]
        offset += len(games)
        if not vecs:
            raise Blocked("BLOCKED_EMPTY_QUERY", "a question has no usable game")
        query_vectors.append(prototype(np.stack(vecs)))
    ranked, _sim, _centered = rank_pool(centroids, names, query_vectors, tau=tau)
    return names, ranked


def recipe_scores(pool, embs, ok_index, recipe):
    """Ensemble score matrix (Q, P) for the recipe's aggregation/rule."""
    cands, ques = pool["candidates"], pool["queries"]
    names = sorted({pid for _g, pid, _s, _c in cands})
    index = {p: i for i, p in enumerate(names)}
    n_c = len(cands)
    c_rows = np.array([j for j in range(n_c) if ok_index[j]], dtype=np.int64)
    c_owner = np.array([index[cands[j][1]] for j in c_rows], dtype=np.int64)
    if len(np.unique(c_owner)) != len(names):
        raise Blocked("BLOCKED_EMPTY_CANDIDATE", "a candidate has no usable support game")
    q_rows, q_owner = [], []
    offset = n_c
    for qi, (_qid, games) in enumerate(ques):
        usable = [offset + i for i in range(len(games)) if ok_index[offset + i]]
        if not usable:
            raise Blocked("BLOCKED_EMPTY_QUERY", "a question has no usable game")
        q_rows += usable
        q_owner += [qi] * len(usable)
        offset += len(games)
    q_rows = np.asarray(q_rows, dtype=np.int64)
    q_owner = np.asarray(q_owner, dtype=np.int64)
    total = None
    for model in recipe["models"]:
        vec = embs[model["name"]][model_embedding(recipe, model)]
        fit = t1rank.SupportFit(vec[c_rows], c_owner, len(names),
                                need_whiten=recipe["rule"] in ("whitened", "gaussian"))
        s = t1rank.query_scores(fit, vec[q_rows], q_owner, len(ques),
                                aggregation=recipe["aggregation"], rule=recipe["rule"])
        total = s if total is None else total + s
    return names, total / len(recipe["models"])


def model_embedding(recipe, model):
    """Embedding kind of one recipe model: its own "embedding" field, else the recipe-level one."""
    kind = model.get("embedding") or recipe.get("embedding", "tta")
    if kind not in ("tta", "sym0"):
        raise ValueError(f"model {model['name']}: embedding must be tta or sym0, got {kind!r}")
    return kind


def model_syms_for(recipe):
    """Per-model symmetry lists: sym0-only models skip the other symmetries."""
    if recipe.get("mode") == "legacy":
        return None
    syms = tuple(recipe["syms"])
    out = {m["name"]: (0,) for m in recipe["models"] if model_embedding(recipe, m) == "sym0" and len(syms) > 1}
    return out or None


# =========================================================================== writing & checking
def write_csv(path: Path, header, rows, *, lineterminator="\r\n", bom=False):
    if path.exists():
        raise FileExistsError(path)
    with path.open("x", newline="", encoding="utf-8-sig" if bom else "utf-8") as handle:
        writer = csv.writer(handle, lineterminator=lineterminator)
        writer.writerow(list(header))
        for row in rows:
            writer.writerow(list(row))


def check_output(path: Path, header, expected_qids, pool_of_qid, pool_sets, top_k):
    errors = []
    rows = 0
    seen = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        got_header = next(reader, None)
        if got_header != list(header):
            errors.append("header mismatch")
        for line, row in enumerate(reader, start=2):
            rows += 1
            if len(row) != 1 + top_k:
                errors.append(f"line {line}: {len(row)} fields")
                continue
            qid, preds = row[0], row[1:]
            seen.append(qid)
            pool = pool_of_qid.get(qid)
            if pool is None:
                errors.append(f"line {line}: unknown question")
                continue
            if any(not p or p.lower() in ("nan", "none", "null") for p in preds):
                errors.append(f"line {line}: empty prediction")
            if len(set(preds)) != top_k:
                errors.append(f"line {line}: predictions not distinct")
            if any(p not in pool_sets[pool] for p in preds):
                errors.append(f"line {line}: prediction outside its pool")
    if seen != list(expected_qids):
        errors.append("question order/set differs from the sample submission")
    return {"valid": not errors, "rows": rows, "errors": errors[:10], "error_count": len(errors),
            "top_k": top_k}


# =========================================================================== schema
def build_schema(files, docs, pools, pairing, sample, game_results, job_index, archive_info):
    per_pool = {}
    all_colors = Counter()
    for name, pool in pools.items():
        cands, ques = pool["candidates"], pool["queries"]
        per_player = Counter(pid for _g, pid, _s, _c in cands)
        sizes = Counter(len(g) for _q, g in ques)
        c_colors = Counter(c for _g, _p, _s, c in cands)
        q_colors = Counter(c for _q, g in ques for _s, c in g)
        all_colors.update(c_colors)
        all_colors.update(q_colors)
        lo, hi = job_index[name]
        res = game_results[lo:hi]
        n_c = len(cands)
        support_digests = {t1core.sha256_text(s) for _g, _p, s, _c in cands}
        query_digests = [t1core.sha256_text(s) for _q, g in ques for s, _c in g]
        per_pool[name] = {
            "candidates": len(per_player),
            "candidate_games": n_c,
            "games_per_candidate": dict(sorted(Counter(per_player.values()).items())),
            "questions": len(ques),
            "question_id_prefixes": dict(Counter(prefix_of(q) for q, _g in ques)),
            "player_id_prefixes": dict(Counter(prefix_of(p) for p in per_player)),
            "num_games_histogram": {str(k): v for k, v in sorted(sizes.items())},
            "query_games": int(sum(sizes[k] * k for k in sizes)),
            "support_colors": dict(c_colors),
            "query_colors": dict(q_colors),
            "duplicate_game_ids": n_c - len({g for g, _p, _s, _c in cands}),
            "duplicate_question_ids": len(ques) - len({q for q, _g in ques}),
            "exact_support_duplicates": n_c - len(support_digests),
            "exact_support_query_overlap": sum(d in support_digests for d in query_digests),
            "square": len(ques) == len(per_player),
            "support_facts": facts_summary(res[:n_c]),
            "query_facts": facts_summary(res[n_c:]),
            "sources": pool["sources"],
            "layouts": pool["layouts"],
        }
    board_sizes = sorted({int(k) for p in per_pool.values() for part in ("support_facts", "query_facts")
                          for k in p[part].get("board_size", {}) if k.lstrip("-").isdigit()})
    hd_values = sorted({k for p in per_pool.values() for part in ("support_facts", "query_facts")
                        for k in p[part].get("hd", {})})
    setup_games = sum(p[part].get("setup", {}).get(k, 0) for p in per_pool.values()
                      for part in ("support_facts", "query_facts")
                      for k in ("root_AB_games", "root_AW_games", "root_AE_games", "nonroot_setup_games"))
    pass_moves = sum(p[part].get("passes", {}).get("pass_moves", 0) for p in per_pool.values()
                     for part in ("support_facts", "query_facts"))
    widths = {l.get("max_sgf_column") for p in pools.values() for l in p["layouts"].values()}
    observed = {
        "pools": sorted(pools),
        "questions_per_pool": {k: v["questions"] for k, v in per_pool.items()},
        "candidates_per_pool": {k: v["candidates"] for k, v in per_pool.items()},
        "games_per_candidate": sorted({int(g) for v in per_pool.values() for g in v["games_per_candidate"]}),
        "num_games_histogram": dict(sorted(sum((Counter(v["num_games_histogram"]) for v in per_pool.values()),
                                               Counter()).items())),
        "max_sgf_column": max((w for w in widths if w is not None), default=None),
        "query_layout": "/".join(sorted({l["layout"] for p in pools.values() for l in p["layouts"].values()})),
        "top_k": sample["top_k"] if sample else None,
        "target_colors": sorted(all_colors),
        "hd_values": hd_values,
        "board_sizes": board_sizes,
        "setup_games": int(setup_games),
        "pass_moves": int(pass_moves),
        "square_pools": all(v["square"] for v in per_pool.values()),
    }
    diffs = [{"field": k, "old": v, "observed": observed.get(k)} for k, v in OLD_SCHEMA.items()
             if observed.get(k) != v]
    return {
        "observed": observed,
        "differences_from_old": diffs,
        "same_as_old": not diffs,
        "pairing_method": pairing,
        "files": [{"rel": f["rel"], "role": f["role"], "header_columns": len(f["header"]),
                   "header_head": f["header"][:6], "bom": f["style"]["bom"], "crlf": f["style"]["crlf"]}
                  for f in files],
        "docs": [str(d) for d in docs],
        "sample_submission": None if not sample else {
            "header": sample["header"], "rows": len(sample["qids"]), "top_k": sample["top_k"]},
        "pools": per_pool,
        "archive": archive_info,
        "one_to_one_note": ("square pools only show Q == P; one question per candidate is never "
                            "assumed by the primary ranking"),
    }


# =========================================================================== main
def load_recipe(path):
    recipe = json.loads(Path(path).read_text())
    for m in recipe["models"]:
        for key in ("name", "run_dir", "checkpoint", "sha256"):
            if key not in m:
                raise ValueError(f"recipe model lacks {key}")
    recipe.setdefault("syms", [0])
    recipe.setdefault("max_moves", 256)
    recipe.setdefault("batch_games", 32)
    recipe.setdefault("chunk_games", 128)
    recipe.setdefault("embedding", "tta" if len(recipe["syms"]) > 1 else "sym0")
    recipe.setdefault("aggregation", "mean")
    recipe.setdefault("rule", "cosine")
    recipe.setdefault("tau", 0.05)
    if recipe.get("mode", "recipe") == "recipe":
        if recipe["aggregation"] not in t1rank.AGGREGATIONS or recipe["rule"] not in t1rank.RULES:
            raise ValueError("unknown aggregation/rule")
        if recipe["embedding"] not in ("tta", "sym0", "per_model"):
            raise ValueError("recipe embedding must be tta, sym0 or per_model")
        for m in recipe["models"]:
            if recipe["embedding"] == "per_model" and m.get("embedding") not in ("tta", "sym0"):
                raise ValueError(f"per_model recipe: model {m['name']} needs embedding tta or sym0")
            if recipe["embedding"] != "per_model" and m.get("embedding") not in (None, recipe["embedding"]):
                raise ValueError(f"model {m['name']} embedding disagrees with the recipe")
            kind = model_embedding(recipe, m)
            if kind == "tta" and len(recipe["syms"]) < 2:
                raise ValueError("tta needs more than one symmetry")
            if kind == "sym0" and 0 not in recipe["syms"]:
                raise ValueError("sym0 needs symmetry 0")
    return recipe


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--test-dir", type=Path)
    src.add_argument("--archive", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--setup-policy", choices=("auto", "strict"), default="auto")
    ap.add_argument("--pool-map", type=Path, default=None)
    ap.add_argument("--one-to-one-declared", action="store_true",
                    help="human read the official text: every candidate answers exactly one question")
    ap.add_argument("--max-skip-fraction", type=float, default=0.05)
    ap.add_argument("--default-color", choices=("B", "W"), default=None,
                    help="only when colour columns are absent and the official README states the side")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--loader-workers", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compare-dir", type=Path, default=None,
                    help="legacy regression: compare written CSVs with same-named files here")
    ap.add_argument("--compare-primary", type=Path, default=None,
                    help="compare submission.csv with this reference CSV")
    ap.add_argument("--save-embeddings", action="store_true")
    ap.add_argument("--inject-model", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    global DEFAULT_COLOR
    DEFAULT_COLOR = args.default_color

    t_start = time.time()
    timings = {}
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"output dir must not exist: {out}")
    if (t1core.REPO / "src") == out or (t1core.REPO / "src") in out.parents:
        raise SystemExit("refusing to write outputs inside the code folders")
    out.mkdir(parents=True)
    recipe = load_recipe(args.recipe)
    receipt = {"status": "STARTED", "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "env": t1core.env_info(), "argv": sys.argv[1:] if argv is None else list(argv),
               "recipe": recipe, "recipe_sha256": t1core.sha256_file(args.recipe),
               "code_sha256": t1core.code_digests(), "setup_policy": args.setup_policy,
               "one_to_one_declared": bool(args.one_to_one_declared),
               "default_color": args.default_color}

    def save_receipt():
        receipt["timings_seconds"] = timings
        receipt["wall_seconds"] = time.time() - t_start
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n")

    try:
        # ---------------------------------------------------------------- inputs
        t0 = time.time()
        archive_info = None
        if args.archive:
            archive_info = {"archive": t1core.file_digest(args.archive)}
            archive_info.update(safe_extract(args.archive, out / "extracted"))
            test_dir = out / "extracted"
        else:
            test_dir = args.test_dir.resolve()
        files, docs = discover_files(test_dir)
        receipt["input_files"] = [dict(t1core.file_digest(f["path"]), role=f["role"], rel=f["rel"])
                                  for f in files]
        if docs:
            (out / "official-docs").mkdir()
            receipt["official_docs"] = []
            for d in docs:
                target = out / "official-docs" / d.relative_to(test_dir).as_posix().replace("/", "__")
                shutil.copyfile(d, target)
                receipt["official_docs"].append(t1core.file_digest(d))
        timings["hash_and_discover"] = time.time() - t0

        cand_files = [f for f in files if f["role"] == "candidates"]
        query_files = [f for f in files if f["role"] in ("queries_wide", "queries_long")]
        sample_files = [f for f in files if f["role"] == "sample"]
        if not cand_files or not query_files:
            raise Blocked("BLOCKED_NO_INPUT", "no candidate or query CSV recognised by header")
        if len(sample_files) > 1:
            raise Blocked("BLOCKED_SAMPLE", "more than one sample submission")
        sample = read_sample(sample_files[0]["path"], sample_files[0]["header"]) if sample_files else None
        t0 = time.time()
        pool_map = json.loads(args.pool_map.read_text()) if args.pool_map else None
        pools, pairing = pair_pools(cand_files, query_files, pool_map)
        timings["read_and_pair"] = time.time() - t0
        log(f"pools {sorted(pools)} via {pairing}")

        # ---------------------------------------------------------------- per-game parse + replay
        t0 = time.time()
        jobs, job_index = [], {}
        for name, pool in pools.items():
            lo = len(jobs)
            jobs += [(f"c:{g}", s, c, args.setup_policy) for g, _p, s, c in pool["candidates"]]
            jobs += [(f"q:{q}:{i}", s, c, args.setup_policy) for q, games in pool["queries"]
                     for i, (s, c) in enumerate(games)]
            job_index[name] = (lo, len(jobs))
        log(f"parsing and replaying {len(jobs)} games with {args.workers} workers")
        results = run_games(jobs, args.workers)
        timings["parse_and_replay"] = time.time() - t0
        schema = build_schema(files, docs, pools, pairing, sample, results, job_index, archive_info)
        (out / "schema.json").write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
        receipt["schema_sha256"] = t1core.sha256_file(out / "schema.json")
        receipt["schema_differences_from_old"] = schema["differences_from_old"]

        # ---------------------------------------------------------------- gates
        hard, warnings = [], []
        if sample is None:
            warnings.append("no sample submission: rows follow query-file order, top_k=5")
        all_qids = [q for name in pools for q, _g in pools[name]["queries"]]
        if len(set(all_qids)) != len(all_qids):
            hard.append("duplicate question_id across the release")
        if sample is not None:
            unknown = set(sample["qids"]) - set(all_qids)
            unasked = set(all_qids) - set(sample["qids"])
            if unknown:
                hard.append(f"sample submission has {len(unknown)} question_ids absent from the query files")
            if unasked:
                warnings.append(f"{len(unasked)} query-file questions are not in the sample submission "
                                "and are not written (the sample defines the upload rows)")
        if sample is not None and len(sample["qids"]) != len(set(sample["qids"])):
            hard.append("sample submission repeats a question_id")
        top_k = sample["top_k"] if sample else 5
        for name, p in schema["pools"].items():
            if p["duplicate_game_ids"]:
                hard.append(f"{name}: duplicate game_id")
            if p["candidates"] < top_k:
                hard.append(f"{name}: fewer candidates than top_k")
            errs = Counter()
            for part in ("support_facts", "query_facts"):
                errs.update(p[part].get("errors", {}))
            if errs.get("size_not_19"):
                hard.append(f"{name}: {errs['size_not_19']} games are not 19x19")
            n_games = p["candidate_games"] + p["query_games"]
            skipped = sum(errs.values())
            if skipped / max(n_games, 1) > args.max_skip_fraction:
                hard.append(f"{name}: {skipped}/{n_games} games unusable ({dict(errs)})")
            elif skipped:
                warnings.append(f"{name}: {skipped} games skipped ({dict(errs)})")
            for part in ("support_facts", "query_facts"):
                hd = p[part].get("hd", {})
                odd = {k: v for k, v in hd.items() if k not in ("0", "1")}
                if odd:
                    warnings.append(f"{name} {part}: HD outside {{0,1}} {odd}; replayed on the board "
                                    "the SGF describes (AB/AW placed if present, HD never mapped)")
                setup = p[part].get("setup", {})
                if setup.get("placed_setup_games"):
                    warnings.append(f"{name} {part}: {setup['placed_setup_games']} games with AB/AW "
                                    "setup stones placed before move 1 (never seen in training)")
            colors = set(p["support_colors"]) | set(p["query_colors"])
            if colors != {"B"}:
                warnings.append(f"{name}: target colours {sorted(colors)} (model trained on both colours)")
            if p["exact_support_query_overlap"]:
                warnings.append(f"{name}: {p['exact_support_query_overlap']} query games equal a support game")
            if not p["square"]:
                warnings.append(f"{name}: {p['questions']} questions vs {p['candidates']} candidates (not square)")
        receipt["warnings"] = warnings
        receipt["hard_gate_failures"] = hard
        if hard:
            raise Blocked("BLOCKED_GATE", "; ".join(hard[:5]))

        # ---------------------------------------------------------------- models
        import torch
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise Blocked("BLOCKED_NO_CUDA", "CUDA requested but unavailable")
        t0 = time.time()
        models, model_info = [], []
        for m in recipe["models"]:
            if args.inject_model:
                from go_stage2.train import build_model
                cfg = json.loads(Path(args.inject_model).read_text())
                torch.manual_seed(0)
                model = build_model(cfg).eval().to(device)
                info = {"name": m["name"], "injected": True}
            else:
                model, info = t1core.load_model(m["run_dir"], m["checkpoint"], m["sha256"], device)
                info["name"] = m["name"]
            models.append((m["name"], model))
            model_info.append(info)
        receipt["models"] = model_info
        timings["load_models"] = time.time() - t0

        # ---------------------------------------------------------------- embed + rank per pool
        loader_workers = args.loader_workers if args.loader_workers is not None else max(1, args.workers - 2)
        predictions = {}
        secondary = {}
        legacy_rows = defaultdict(dict)
        pool_sets = {}
        pool_of_qid = {}
        receipt["pools"] = {}
        for name, pool in pools.items():
            lo, hi = job_index[name]
            replayed = [(k, rec, err, hs) for k, rec, err, hs, _f in results[lo:hi]]
            t0 = time.time()
            embs, _skipped, stats = t1core.embed_replayed(
                replayed, models, device, syms=tuple(recipe["syms"]), max_moves=recipe["max_moves"],
                batch_games=recipe["batch_games"], chunk_games=recipe["chunk_games"],
                loader_workers=loader_workers, progress_label=name, log=log,
                length_sorted=recipe.get("mode") != "legacy" and recipe.get("batch_order") == "length",
                model_syms=model_syms_for(recipe))
            ok = embs[models[0][0]]["valid"]
            timings[f"embed_{name}"] = time.time() - t0
            t0 = time.time()
            names_sorted = sorted({pid for _g, pid, _s, _c in pool["candidates"]})
            pool_sets[name] = set(names_sorted)
            for q, _g in pool["queries"]:
                pool_of_qid[q] = name
            if recipe.get("mode") == "legacy":
                names, ranked = legacy_rank(pool, embs[models[0][0]], ok, recipe["tau"])
                for variant, lists in ranked.items():
                    for (q, _g), r in zip(pool["queries"], lists):
                        legacy_rows[variant][q] = r[:top_k]
            else:
                names, scores = recipe_scores(pool, embs, ok, recipe)
                top = t1rank.topk_from_scores(scores, top_k)
                for (q, _g), row in zip(pool["queries"], top):
                    predictions[q] = [names[j] for j in row]
                if args.one_to_one_declared and len(pool["queries"]) == len(names):
                    htop = t1rank.hungarian_topk(scores, top_k)
                    for (q, _g), row in zip(pool["queries"], htop):
                        secondary[q] = [names[j] for j in row]
            timings[f"rank_{name}"] = time.time() - t0
            receipt["pools"][name] = {"embed": stats, "candidates": len(names_sorted),
                                      "questions": len(pool["queries"])}
            if args.save_embeddings:
                kinds = {m["name"]: ("sym0" if recipe.get("mode") == "legacy" else model_embedding(recipe, m))
                         for m in recipe["models"]}
                np.savez_compressed(out / f"embeddings_{name}.npz", valid=ok,
                                    keys=np.array([r[0] for r in replayed], dtype=object),
                                    **{f"{m}_{kinds[m]}": embs[m][kinds[m]] for m, _ in models})
            del embs

        # ---------------------------------------------------------------- write + check
        t0 = time.time()
        order = sample["qids"] if sample else all_qids
        header = sample["header"] if sample else ["question_id"] + [f"top_{i}" for i in range(1, 6)]
        sample_style = next((f["style"] for f in sample_files), {"bom": False, "crlf": True})
        term = "\r\n" if sample_style["crlf"] else "\n"
        outputs = {}
        if recipe.get("mode") == "legacy":
            for variant in ("cosine", "centered", "sinkhorn", "hungarian"):
                path = out / f"submission-{variant}.csv"
                write_csv(path, header, ([q, *legacy_rows[variant][q]] for q in order))
                outputs[variant] = path
        else:
            path = out / "submission.csv"
            write_csv(path, header, ([q, *predictions[q]] for q in order), lineterminator=term,
                      bom=sample_style["bom"])
            outputs["primary"] = path
            if secondary and all(q in secondary for q in order):
                path2 = out / "submission-hungarian-secondary.csv"
                write_csv(path2, header, ([q, *secondary[q]] for q in order), lineterminator=term,
                          bom=sample_style["bom"])
                outputs["hungarian_secondary_one_to_one_declared"] = path2
        checks = {}
        for label, path in outputs.items():
            checks[label] = check_output(path, header, order, pool_of_qid, pool_sets, top_k)
        if schema["same_as_old"] and set(pools) == {"pub", "priv"}:
            from go_stage0.submission import SubmissionError, check_submission
            src_c = {n: test_dir / pools[n]["sources"]["candidates"][0] for n in pools}
            src_q = {n: test_dir / pools[n]["sources"]["queries"][0] for n in pools}
            for label, path in outputs.items():
                try:
                    checks[label]["frozen_check_submission"] = check_submission(
                        path, src_c["pub"], src_c["priv"], src_q["pub"], src_q["priv"])
                except SubmissionError as exc:
                    checks[label]["frozen_check_submission"] = {"valid": False, "error": str(exc)}
                    checks[label]["valid"] = False
        receipt["outputs"] = {label: t1core.file_digest(p) for label, p in outputs.items()}
        receipt["checks"] = checks
        (out / "checker.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
        timings["write_and_check"] = time.time() - t0
        if args.compare_dir or args.compare_primary:
            comparison = {}
            for label, path in outputs.items():
                if label == "primary" and args.compare_primary:
                    ref = args.compare_primary
                elif args.compare_dir:
                    ref = args.compare_dir / path.name
                else:
                    continue
                if ref.exists():
                    a, b = path.read_bytes(), ref.read_bytes()
                    la, lb = a.splitlines(), b.splitlines()
                    comparison[path.name] = {
                        "identical": a == b, "sha256": t1core.sha256_file(path),
                        "reference_sha256": t1core.sha256_file(ref),
                        "differing_lines": sum(x != y for x, y in zip(la, lb)) + abs(len(la) - len(lb))}
                else:
                    comparison[path.name] = {"identical": False, "reference_missing": str(ref)}
            receipt["comparison"] = comparison
        if not all(c["valid"] for c in checks.values()):
            raise Blocked("BLOCKED_CHECKER", "an output failed the checker")
        receipt["status"] = "DONE"
        receipt["primary_output"] = str(outputs.get("primary", ""))
        log("done:", json.dumps({k: v["sha256"] for k, v in receipt["outputs"].items()}))
        return 0
    except Blocked as exc:
        receipt["status"] = exc.status
        receipt["blocked_detail"] = exc.detail
        log("BLOCKED", exc.status, exc.detail)
        return 2
    except Exception as exc:  # noqa: BLE001 - recorded, then re-raised with its traceback
        receipt["status"] = "FAILED"
        receipt["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        log("FAILED", receipt["error"])
        raise
    finally:
        save_receipt()


if __name__ == "__main__":
    sys.exit(main())
