#!/usr/bin/env python3
"""Run normalized/symmetry SGF overlap audit against frozen game index."""
import argparse
import sys
from pathlib import Path
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
from go_stage0.overlap import audit_normalized_overlap, write_report

parser = argparse.ArgumentParser()
parser.add_argument("csv", nargs="+", type=Path)
parser.add_argument("--index", required=True, type=Path)
parser.add_argument("--database", required=True, type=Path)
parser.add_argument("--summary", required=True, type=Path)
args = parser.parse_args()
report = audit_normalized_overlap(args.csv, args.index, args.database)
write_report(report, args.summary)
print(report)
