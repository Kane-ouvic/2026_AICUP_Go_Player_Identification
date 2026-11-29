#!/usr/bin/env python3
"""Build private on-disk game index and leakage-gated validation episodes."""
import argparse
import json
import sys
from pathlib import Path
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
from go_stage0.index import build_index

parser = argparse.ArgumentParser()
parser.add_argument("csv", nargs="+", type=Path)
parser.add_argument("--database", required=True, type=Path)
parser.add_argument("--manifest-dir", required=True, type=Path)
parser.add_argument("--audit-report", required=True, type=Path)
parser.add_argument("--summary", required=True, type=Path)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
report = build_index(args.csv, args.database, args.manifest_dir,
                     audit_report=args.audit_report, seed=args.seed)
args.summary.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
print(json.dumps(report, sort_keys=True))
