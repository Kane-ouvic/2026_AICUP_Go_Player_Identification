"""Player-disjoint competition-style episodes and official identification metrics."""

import hashlib
import math
import random
from collections import Counter
from dataclasses import dataclass


def split_players(player_ids, *, seed=42, val_fraction=0.2):
    """Stable split by hashed identity; independent of input/file order."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    train, val = [], []
    for player in sorted(set(player_ids)):
        digest = hashlib.sha256(f"{seed}\0{player}".encode()).digest()
        bucket = int.from_bytes(digest[:8], "big") / 2**64
        (val if bucket < val_fraction else train).append(player)
    if not train or not val:
        raise ValueError("split produced an empty partition; use more players or a different seed")
    return train, val


def find_split_fingerprint_overlap(player_fingerprints, train_players, val_players):
    """Return exact game fingerprints present on both sides of a player split.

    Fingerprints should be SHA-256 of the *same canonical SGF representation*
    for every game. For a million-game audit, use an on-disk SQL equivalent.
    """
    train_players, val_players = set(train_players), set(val_players)
    if train_players & val_players:
        raise ValueError("player identity overlap between train and validation")
    train_hashes = {fingerprint for player in train_players
                    for fingerprint in player_fingerprints.get(player, ())}
    val_hashes = {fingerprint for player in val_players
                  for fingerprint in player_fingerprints.get(player, ())}
    return train_hashes & val_hashes


@dataclass(frozen=True)
class Question:
    player_id: str
    game_ids: tuple


@dataclass(frozen=True)
class Episode:
    candidates: tuple
    support: dict
    questions: tuple


def sample_episode(player_games, *, n_way, support_games=100, query_games=10,
                   questions_per_player=1, seed=42, episode_number=0):
    """Sample disjoint support/query games for previously unseen identities.

    ``player_games`` maps player IDs to stable unique game handles. A caller must
    pass *only* meta-validation identities; no training player may be present.
    """
    if n_way < 5 or support_games < 1 or not 5 <= query_games <= 20 or questions_per_player < 1:
        raise ValueError("n_way>=5, support>=1, 5<=query<=20, questions_per_player>=1 required")
    eligible = sorted(p for p, games in player_games.items()
                      if len(set(games)) >= 1 + 5 * questions_per_player)
    if len(eligible) < n_way:
        raise ValueError(f"need {n_way} eligible players; found {len(eligible)}")
    rng = random.Random(f"{seed}:{episode_number}")
    candidates = tuple(rng.sample(eligible, n_way))
    support = {}
    questions = []
    for player in candidates:
        handles = sorted(set(player_games[player]))
        rng.shuffle(handles)
        reserve = 5 * questions_per_player
        n_support = min(support_games, len(handles) - reserve)
        n_query_each = min(query_games, (len(handles) - n_support) // questions_per_player)
        if n_query_each < 5:
            raise AssertionError("episode sampler failed to reserve five query games")
        support[player] = tuple(handles[:n_support])
        offset = n_support
        for _ in range(questions_per_player):
            questions.append(Question(player, tuple(handles[offset:offset + n_query_each])))
            offset += n_query_each
    rng.shuffle(questions)
    return Episode(candidates, support, tuple(questions))


def score_rank(rank):
    return math.exp(-(rank - 1)) if rank is not None and 1 <= rank <= 5 else 0.0


def evaluate_rankings(records):
    """Evaluate (truth, ranked candidate IDs, optional ranked scores) records.

    Rankings may contain all candidates; metrics follow official top-five scoring.
    MRR is truncated at five to match the available submission ranking.
    """
    rows = list(records)
    if not rows:
        raise ValueError("at least one question is required")
    histogram = Counter()
    margins = []
    total_score = total_reciprocal = 0.0
    for truth, ranking, scores in rows:
        if len(ranking) < 5 or len(set(ranking[:5])) != 5:
            raise ValueError("ranking requires five distinct candidates")
        if scores is not None:
            if len(scores) < 2 or not all(math.isfinite(x) for x in scores[:2]):
                raise ValueError("top two scores must be finite")
            margins.append(scores[0] - scores[1])
        try:
            rank = ranking[:5].index(truth) + 1
        except ValueError:
            rank = None
        histogram[str(rank) if rank else "miss"] += 1
        total_score += score_rank(rank)
        total_reciprocal += 1 / rank if rank else 0
    n = len(rows)
    return {
        "questions": n, "official_exponential_top5": total_score / n,
        "top1_accuracy": histogram["1"] / n,
        "top5_recall": (n - histogram["miss"]) / n,
        "mrr_at_5": total_reciprocal / n,
        "rank_histogram": {key: histogram[key] for key in ("1", "2", "3", "4", "5", "miss")},
        "margin_top1_top2_mean": sum(margins) / len(margins) if margins else None,
        "margin_count": len(margins),
    }
