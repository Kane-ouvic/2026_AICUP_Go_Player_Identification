#!/usr/bin/env python3
"""Stage-0 CLI: audit training CSVs or smoke-test the episode/metric path."""

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
from go_stage0.audit import audit_csvs, write_report
from go_stage0.validation import evaluate_rankings, sample_episode, split_players


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("csv", nargs="+", type=Path)
    audit.add_argument("--database", required=True, type=Path)
    audit.add_argument("--output", required=True, type=Path)
    audit.add_argument("--max-rows", type=int)
    sub.add_parser("smoke")
    args = parser.parse_args()
    if args.command == "audit":
        report = audit_csvs(args.csv, args.database, max_rows=args.max_rows)
        write_report(report, args.output)
        print(json.dumps({"coverage": report["coverage"],
                          "rows": report["counts"].get("rows", 0), "players": report["players"],
                          "parse_errors": report["counts"].get("sgf_parse_errors", 0)}))
    else:
        games = {f"p{i}": [f"p{i}/g{j}" for j in range(15)] for i in range(40)}
        train, val = split_players(games)
        episode = sample_episode({p: games[p] for p in val}, n_way=5, support_games=8)
        rows = [(q.player_id, [q.player_id] + [p for p in episode.candidates if p != q.player_id],
                 [1.0, 0.0]) for q in episode.questions]
        print(json.dumps({"meta_train": len(train), "meta_val": len(val),
                          "episode_questions": len(episode.questions), "metrics": evaluate_rankings(rows)}))


if __name__ == "__main__":
    main()
