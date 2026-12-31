"""CLI entrypoint for Phase 1 baseline validation tuning and frozen test evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import yaml

from vulnformer.models import test_runner, val_runner


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Task 4 baselines strictly separated into validation tuning and one-time test eval."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("ml/configs/phase1_baselines.yaml"),
        help="YAML experiment config relative to repo root (or absolute).",
    )
    parser.add_argument(
        "--stage",
        choices=("val", "test"),
        required=True,
        help="'val' tunes hyperparameters & thresholds on validation only; 'test' evaluates frozen artifacts once.",
    )
    parser.add_argument(
        "--dev-run",
        action="store_true",
        help="Quick Track D smoke run in --stage val (never used for reported results).",
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=None,
        help=(
            "Optional subset of validation tracks for '--stage val' "
            "(e.g. --tracks track_a_primevul). Accepts space- or comma-separated names."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path override for '--stage val' (e.g. scratch/track_a_probe.json).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing test output JSON in --stage test.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow writing results when git_dirty is True or None (unknown).",
    )
    return parser.parse_args(argv)


def main(
    argv: Optional[list[str]] = None,
    repo_root: Optional[Path] = None,
) -> int:
    args = parse_args(argv)
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[4]
    cfg_path = args.config if args.config.is_absolute() else (root / args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    try:
        config_rel = str(cfg_path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        config_rel = str(args.config).replace("\\", "/")

    if args.stage == "val":
        result = val_runner.run_validation_stage(
            root,
            cfg,
            cfg_path=cfg_path,
            config_rel=config_rel,
            dev_run=args.dev_run,
            allow_dirty=args.allow_dirty,
            selected_tracks=args.tracks,
            output_path=args.output,
        )
    else:
        result = test_runner.run_test_stage(
            root,
            cfg,
            cfg_path=cfg_path,
            config_rel=config_rel,
            dev_run=args.dev_run,
            force=args.force,
            allow_dirty=args.allow_dirty,
            selected_tracks=args.tracks,
            output_path=args.output,
        )

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
