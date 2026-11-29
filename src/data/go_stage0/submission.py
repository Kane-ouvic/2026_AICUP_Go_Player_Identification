"""Strict, streaming checker for the tutorial player-identification submission."""

import csv
from collections import Counter
from pathlib import Path


SUBMISSION_HEADER = ("question_id", "top_1", "top_2", "top_3", "top_4", "top_5")
CANDIDATE_REQUIRED = frozenset(("game_id", "player_id", "sgf_content", "color"))
QUERY_REQUIRED = frozenset(("question_id", "num_games")) | frozenset(
    f"{kind}_{i}" for kind in ("sgf", "color") for i in range(1, 21)
)


class SubmissionError(ValueError):
    """The submission or one of its reference CSVs violates the tutorial contract."""


def _reader(path, required, *, exact=False):
    handle = Path(path).open(newline="", encoding="utf-8-sig")
    reader = csv.reader(handle)
    try:
        header = next(reader)
    except StopIteration:
        handle.close()
        raise SubmissionError(f"{path}: empty CSV") from None
    if len(header) != len(set(header)):
        handle.close()
        raise SubmissionError(f"{path}: duplicate header columns")
    if exact and tuple(header) != tuple(required):
        handle.close()
        raise SubmissionError(f"{path}: header must be exactly {','.join(required)}")
    missing = set(required) - set(header)
    if missing:
        handle.close()
        raise SubmissionError(f"{path}: missing required columns {sorted(missing)}")
    return handle, reader, {name: idx for idx, name in enumerate(header)}, len(header)


def _rows(path, required, *, exact=False):
    handle, reader, index, width = _reader(path, required, exact=exact)
    try:
        for line, row in enumerate(reader, start=2):
            if len(row) != width:
                raise SubmissionError(f"{path}:{line}: expected {width} fields, found {len(row)}")
            yield line, row, index
    finally:
        handle.close()


def _value(path, line, row, index, key):
    value = row[index[key]].strip()
    if not value or value.lower() in ("nan", "none", "null"):
        raise SubmissionError(f"{path}:{line}: empty/NaN {key}")
    return value


def _candidate_ids(path, split, expected_players, expected_games_per_player):
    players = Counter()
    game_ids = set()
    for line, row, index in _rows(path, CANDIDATE_REQUIRED):
        player = _value(path, line, row, index, "player_id")
        game = _value(path, line, row, index, "game_id")
        if not player.startswith(f"{split}_p_"):
            raise SubmissionError(f"{path}:{line}: player_id {player!r} lacks {split}_p_ prefix")
        if not game.startswith(f"{split}_"):
            raise SubmissionError(f"{path}:{line}: game_id {game!r} lacks {split}_ prefix")
        if game in game_ids:
            raise SubmissionError(f"{path}:{line}: duplicate game_id {game!r}")
        game_ids.add(game)
        players[player] += 1
    if len(players) != expected_players:
        raise SubmissionError(f"{path}: expected {expected_players} candidate players, found {len(players)}")
    if expected_games_per_player is not None:
        wrong = [(player, count) for player, count in players.items()
                 if count != expected_games_per_player]
        if wrong:
            raise SubmissionError(f"{path}: expected {expected_games_per_player} games per candidate; "
                                  f"found {wrong[:3]}")
    return set(players), sum(players.values())


def _question_ids(path, split, expected_questions):
    questions = set()
    for line, row, index in _rows(path, QUERY_REQUIRED):
        qid = _value(path, line, row, index, "question_id")
        if not qid.startswith(f"{split}_"):
            raise SubmissionError(f"{path}:{line}: question_id {qid!r} lacks {split}_ prefix")
        if qid in questions:
            raise SubmissionError(f"{path}:{line}: duplicate question_id {qid!r}")
        questions.add(qid)
        raw = _value(path, line, row, index, "num_games")
        try:
            n_games = int(raw)
        except ValueError:
            raise SubmissionError(f"{path}:{line}: num_games must be integer, got {raw!r}") from None
        if not 5 <= n_games <= 20:
            raise SubmissionError(f"{path}:{line}: num_games must be 5–20, got {n_games}")
    if len(questions) != expected_questions:
        raise SubmissionError(f"{path}: expected {expected_questions} questions, found {len(questions)}")
    return questions


def check_submission(submission, public_candidates, private_candidates,
                     public_queries, private_queries, *, expected_questions_per_split=400,
                     expected_candidate_players=400, expected_games_per_candidate=100):
    """Validate one combined CSV against public/private tutorial reference files.

    Only ID/count columns are accessed after checking tutorial-required headers.
    No SGF contents or prediction values are generated or retained.
    """
    if expected_questions_per_split < 1 or expected_candidate_players < 5:
        raise ValueError("expected question count must be positive and pool must have >=5 players")
    pools = {}
    questions = {}
    candidate_rows = {}
    for split, candidate_path, query_path in (
        ("pub", public_candidates, public_queries),
        ("priv", private_candidates, private_queries),
    ):
        pools[split], candidate_rows[split] = _candidate_ids(
            candidate_path, split, expected_candidate_players, expected_games_per_candidate
        )
        questions[split] = _question_ids(query_path, split, expected_questions_per_split)
    seen = set()
    rows = 0
    by_split = Counter()
    for line, row, index in _rows(submission, SUBMISSION_HEADER, exact=True):
        qid = _value(submission, line, row, index, "question_id")
        if qid in seen:
            raise SubmissionError(f"{submission}:{line}: duplicate question_id {qid!r}")
        seen.add(qid)
        split = "pub" if qid.startswith("pub_") else "priv" if qid.startswith("priv_") else None
        if split is None or qid not in questions[split]:
            raise SubmissionError(f"{submission}:{line}: unknown question_id {qid!r}")
        predictions = [_value(submission, line, row, index, f"top_{i}") for i in range(1, 6)]
        if len(set(predictions)) != 5:
            raise SubmissionError(f"{submission}:{line}: top_1..top_5 must be distinct")
        unknown = [player for player in predictions if player not in pools[split]]
        if unknown:
            raise SubmissionError(f"{submission}:{line}: predictions outside {split} candidate pool: {unknown}")
        rows += 1
        by_split[split] += 1
    expected = questions["pub"] | questions["priv"]
    missing = sorted(expected - seen)
    if missing:
        raise SubmissionError(f"{submission}: missing {len(missing)} questions, e.g. {missing[:3]}")
    if rows != 2 * expected_questions_per_split:
        raise SubmissionError(f"{submission}: expected {2 * expected_questions_per_split} rows, found {rows}")
    return {"valid": True, "submission_rows": rows, "questions": dict(by_split),
            "candidate_players": {split: len(pools[split]) for split in pools},
            "candidate_games": candidate_rows}
