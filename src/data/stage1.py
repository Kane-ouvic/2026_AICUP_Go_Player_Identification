#!/usr/bin/env python3
"""Stage-1 tutorial baseline: preprocess, train on meta-train, evaluate frozen episodes."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # <repo>/src: artefacts are never written next to the code
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)


def private_path(path):
    """Data, checkpoints and raw predictions must live outside this Git checkout."""
    path = Path(path).absolute()
    if path == ROOT or ROOT in path.parents:
        raise SystemExit(f"refusing to write private artifacts inside the repository: {path}")
    return path


def write_report(report, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("x") as handle:
        handle.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    os.replace(partial, path)


def git_commit():
    try:
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("STAGE1_SOURCE_COMMIT", "unknown")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    frozen = argparse.ArgumentParser(add_help=False)
    frozen.add_argument("--manifest-dir", required=True, type=Path)
    frozen.add_argument("--index-report", required=True, type=Path)
    frozen.add_argument("--overlap-report", required=True, type=Path)

    pre = sub.add_parser("preprocess", parents=[frozen])
    pre.add_argument("csv", nargs="+", type=Path)
    pre.add_argument("--index", required=True, type=Path)
    pre.add_argument("--output", required=True, type=Path)
    pre.add_argument("--workers", type=int, default=1)

    tr = sub.add_parser("train")
    tr.add_argument("--store", required=True, type=Path)
    tr.add_argument("--run-dir", required=True, type=Path)
    tr.add_argument("--device")
    tr.add_argument("--require-cuda", action="store_true")
    tr.add_argument("--log-interval", type=int, default=5000)
    for name, value in (("epochs", 5), ("steps-per-epoch", 15000), ("batch-size", 100),
                        ("learning-rate", 1e-4), ("margin", 0.5), ("seed", 42), ("num-workers", 8),
                        ("channels", 128), ("blocks", 16), ("embed-dim", 256)):
        tr.add_argument(f"--{name}", type=type(value), default=value)

    ev = sub.add_parser("evaluate", parents=[frozen])
    ev.add_argument("--store", required=True, type=Path)
    ev.add_argument("--run-dir", required=True, type=Path)
    ev.add_argument("--checkpoint", default="best_model.pt")
    ev.add_argument("--report", required=True, type=Path)
    ev.add_argument("--predictions", type=Path)
    ev.add_argument("--device")
    ev.add_argument("--require-cuda", action="store_true")
    ev.add_argument("--gpu-batch", type=int, default=4096)

    args = parser.parse_args()
    if args.command == "preprocess":
        from go_stage1.store import preprocess
        meta = preprocess(args.csv, args.index, args.manifest_dir, args.index_report, args.overlap_report,
                          private_path(args.output), workers=args.workers)
        print(json.dumps(meta, sort_keys=True))
    else:
        import torch
        if args.require_cuda and not torch.cuda.is_available():
            raise SystemExit("CUDA required but unavailable")
        if args.command == "train":
            from go_stage1.train import TUTORIAL, train
            options = {key: getattr(args, key) for key in TUTORIAL}
            print(json.dumps(train(args.store, private_path(args.run_dir), device=args.device,
                                   log_interval=args.log_interval, **options), sort_keys=True))
        else:
            from go_stage1.evaluate import evaluate
            if args.report.exists():
                raise SystemExit(f"report exists: {args.report}")
            report = evaluate(args.store, args.run_dir, args.manifest_dir, args.index_report,
                              args.overlap_report, checkpoint=args.checkpoint, device=args.device,
                              gpu_batch=args.gpu_batch,
                              predictions=private_path(args.predictions) if args.predictions else None)
            report["source_commit"] = git_commit()
            write_report(report, args.report)
            print(json.dumps({k: report[k] for k in ("official_exponential_top5_mean_over_manifests",
                                                     "checkpoint_sha256")}, sort_keys=True))
            for name, metrics in report["per_manifest"].items():
                print(name, json.dumps({k: metrics[k] for k in ("official_exponential_top5", "top1_accuracy",
                                                                "top5_recall", "mrr_at_5")}))


if __name__ == "__main__":
    main()
