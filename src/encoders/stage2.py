#!/usr/bin/env python3
"""Stage-2: GE2E game-transformer player identification (train, evaluate, predict).

Reuses the Stage-1 store (``scripts/stage1.py preprocess``); no new preprocessing.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)

from stage1 import git_commit, private_path, write_report  # noqa: E402


def add_options(parser, defaults):
    for name, value in defaults.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(flag, type=type(value), default=value)


def main():
    from go_stage2.model import DEFAULT as MODEL_DEFAULT
    from go_stage2.train import TRAIN_DEFAULT

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--store", required=True, type=Path)
    tr.add_argument("--run-dir", required=True, type=Path)
    tr.add_argument("--device")
    tr.add_argument("--require-cuda", action="store_true")
    tr.add_argument("--resume", action="store_true")
    add_options(tr, TRAIN_DEFAULT | MODEL_DEFAULT)

    ev = sub.add_parser("evaluate")
    ev.add_argument("--store", required=True, type=Path)
    ev.add_argument("--run-dir", required=True, type=Path)
    ev.add_argument("--manifest-dir", required=True, type=Path)
    ev.add_argument("--index-report", required=True, type=Path)
    ev.add_argument("--overlap-report", required=True, type=Path)
    ev.add_argument("--checkpoint", default="best_model.pt")
    ev.add_argument("--report", required=True, type=Path)
    ev.add_argument("--predictions", type=Path)
    ev.add_argument("--device")
    ev.add_argument("--require-cuda", action="store_true")
    ev.add_argument("--batch-games", type=int, default=64)
    ev.add_argument("--num-workers", type=int, default=0)
    ev.add_argument("--max-moves", type=int)
    ev.add_argument("--tau", type=float, default=0.05)

    pr = sub.add_parser("predict")
    pr.add_argument("--run-dir", required=True, type=Path)
    pr.add_argument("--checkpoint", default="best_model.pt")
    for name in ("public-candidates", "private-candidates", "public-queries", "private-queries"):
        pr.add_argument(f"--{name}", required=True, type=Path)
    pr.add_argument("--output", required=True, type=Path)
    pr.add_argument("--variant", default="cosine", choices=("cosine", "centered", "sinkhorn", "hungarian"))
    pr.add_argument("--device")
    pr.add_argument("--require-cuda", action="store_true")
    pr.add_argument("--max-moves", type=int, default=256)
    pr.add_argument("--batch-games", type=int, default=64)
    pr.add_argument("--workers", type=int, default=8)
    pr.add_argument("--tau", type=float, default=0.05)

    args = parser.parse_args()
    import torch
    if args.require_cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA required but unavailable")
    if args.command == "train":
        from go_stage2.train import train
        options = {key: getattr(args, key) for key in TRAIN_DEFAULT | MODEL_DEFAULT}
        print(json.dumps(train(args.store, private_path(args.run_dir), device=args.device,
                               resume=args.resume, **options), sort_keys=True))
    elif args.command == "evaluate":
        from go_stage2.evaluate import evaluate
        if args.report.exists():
            raise SystemExit(f"report exists: {args.report}")
        report = evaluate(args.store, args.run_dir, args.manifest_dir, args.index_report, args.overlap_report,
                          checkpoint=args.checkpoint, device=args.device, batch_games=args.batch_games,
                          num_workers=args.num_workers, max_moves=args.max_moves, tau=args.tau,
                          predictions=private_path(args.predictions) if args.predictions else None)
        report["source_commit"] = git_commit()
        write_report(report, args.report)
        print(json.dumps(report["official_exponential_top5_mean_over_manifests"], sort_keys=True))
        for name, variants in report["per_manifest"].items():
            for variant, m in variants.items():
                print(name, variant, json.dumps({k: round(m[k], 4) for k in (
                    "official_exponential_top5", "top1_accuracy", "top5_recall", "mrr_at_5")}))
    else:
        from go_stage2.evaluate import load_run
        from go_stage2.predict import predict
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model, _, _ = load_run(args.run_dir, args.checkpoint, device)
        print(json.dumps(predict(model, public_candidates=args.public_candidates,
                                 private_candidates=args.private_candidates,
                                 public_queries=args.public_queries, private_queries=args.private_queries,
                                 output=private_path(args.output), device=device, variant=args.variant,
                                 max_moves=args.max_moves, batch_games=args.batch_games,
                                 workers=args.workers, tau=args.tau), sort_keys=True))


if __name__ == "__main__":
    main()
