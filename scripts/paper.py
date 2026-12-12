"""Small entry point for the five DxSkill conditions. Run from the repository root."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from clinical_skill_loop.agent.skills import verify_snapshot
from clinical_skill_loop.data.archive import sha256_file
from clinical_skill_loop.experiments.config import load_config
from clinical_skill_loop.experiments.serving import validate_serving

PILOT = "splits/pilot-seed42.json"
TRAIN = "splits/train1000-holdout400-seed42.json"
EVAL = "splits/confirmation400-matchedmix-seed20260924.json"
MODES = {
    "F1": ("trajectory-only", "feedback-trajectory-only-64k"),
    "F2": ("score-only-trajectory", "feedback-score-only-64k"),
    "F3": ("score-gold-trajectory", "feedback-64k"),
    "F4": ("score-gold-guideline-trajectory", "feedback-gold-guideline-64k"),
    "F5": ("score-gold-trajectory", "feedback-64k"),
}
CUTOFFS = [50, 100, 150, 250]


def verified_split(path):
    with Path("splits/SHA256SUMS").open() as stream:
        hashes = {name: digest for digest, name in map(str.split, stream)}
    if sha256_file(Path(path)) != hashes[Path(path).name]:
        raise ValueError(
            f"Unexpected split digest for {path}. Check archive version and split settings."
        )


def prepare(archive, run):
    cli = ["-m", "clinical_skill_loop.cli"]
    run(*cli, "audit-data", archive)
    commands = {
        PILOT: [*cli, "split", archive, "--train", 100, "--holdout", 400, "--seed", 42],
        TRAIN: [*cli, "extend-split", archive, "--split", PILOT, "--train", 1000],
        EVAL: [
            "scripts/evaluation/prepare_confirmation_split.py",
            archive,
            "--parent",
            TRAIN,
            "--seed",
            20260924,
        ],
    }
    for dest, cmd in commands.items():
        if not Path(dest).exists():
            run(*cmd, "--output", dest)
        verified_split(dest)


def frozen_snapshot(root, count):
    """Use the published version after this many cases, even if the last edit failed."""
    audit = json.loads((root / "audit.json").read_text())
    if audit["verified_training_cases"] < count or audit["manifest_sha256"] != sha256_file(
        root / "manifest.json"
    ):
        raise ValueError("Missing or stale training audit")
    rows = json.loads((root / "checkpoints.json").read_text())
    matches = [row for row in rows if row["training_cases"] == count]
    if len(matches) != 1:
        raise ValueError(f"No unique checkpoint for {count} cases")
    row = matches[0]
    snapshot = root / "skills" / f"v{int(row['version'])}"
    if verify_snapshot(snapshot)["tree_sha256"] != row["tree_sha256"]:
        raise ValueError("Skill snapshot differs from its recorded checkpoint")
    return snapshot


def train_commands(args):
    gemma = args.student == "gemma"
    config = "configs/gemma/learning.toml" if gemma else "configs/learning.toml"
    mode, name = MODES[args.condition]
    feedback = "configs/gemma/feedback.toml" if gemma else f"configs/{name}.toml"
    flags = []
    if args.teacher_edits and (gemma or args.condition not in ("F1", "F2", "F3")):
        raise ValueError("Teacher editing is provided for Qwen F1–F3 only")
    needs_teacher = args.condition == "F5" or args.teacher_edits
    if needs_teacher != bool(args.teacher_manifest):
        raise ValueError("Supply --teacher-manifest for F5 or teacher editing only")
    if needs_teacher and args.teacher_endpoint == args.endpoint:
        raise ValueError("A distinct teacher endpoint is required")
    if args.condition == "F5":
        flags += [
            "--teacher-config",
            "configs/personalized-teacher-native.toml",
            "--teacher-endpoint",
            args.teacher_endpoint,
            "--teacher-serving-manifest",
            args.teacher_manifest,
        ]
    elif args.teacher_edits:
        feedback = feedback.replace("feedback-", "feedback-qwen38-")
        flags += [
            "--reflection-endpoint",
            args.teacher_endpoint,
            "--reflection-serving-manifest",
            args.teacher_manifest,
        ]
    if args.resume:
        flags.append("--resume")
    return [
        [
            "-m",
            "clinical_skill_loop.experiments.learning",
            args.archive,
            "--split",
            TRAIN,
            "--config",
            config,
            "--feedback-mode",
            mode,
            "--feedback-config",
            feedback,
            "--endpoint",
            args.endpoint,
            "--serving-manifest",
            args.manifest,
            *flags,
            "--stop-after",
            250,
            "--checkpoints",
            0,
            *CUTOFFS,
            "--output",
            args.output,
        ],
        [
            "scripts/evaluation/audit_learning.py",
            args.output,
            args.archive,
            "--split",
            TRAIN,
            "--partial",
        ],
    ]


def eval_commands(args):
    cfg = (
        "configs/gemma/evaluation.toml"
        if args.student == "gemma"
        else "configs/diagnosis-32k-probe.toml"
    )
    if not args.dry_run:
        validate_serving(json.loads(args.manifest.read_text()), load_config(Path(cfg)), args.endpoint)
    flags = []
    if args.training:
        flags = ["--skills-snapshot", frozen_snapshot(args.training, args.checkpoint)]
    elif args.checkpoint != 250:
        raise ValueError("Choose a checkpoint only with --training")
    return [
        [
            "-m",
            "clinical_skill_loop.experiments.baseline",
            args.archive,
            "--split",
            EVAL,
            "--config",
            cfg,
            "--partition",
            "holdout",
            "--endpoints",
            args.endpoint,
            "--workers-per-endpoint",
            args.workers,
            "--serving-manifest",
            args.manifest,
            *flags,
            "--output",
            args.output,
        ],
        ["scripts/evaluation/audit.py", args.output, args.archive, "--split", EVAL],
    ]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    stages = p.add_subparsers(dest="stage", required=True)
    setup = stages.add_parser("prepare", help="Generate private splits and verify their checksums")
    setup.add_argument("archive", type=Path)
    train = stages.add_parser("train", help="Learn from the first 250 cases, then audit")
    train.add_argument("condition", choices=MODES)
    train.add_argument("--teacher-manifest", type=Path)
    train.add_argument("--teacher-endpoint", default="http://127.0.0.1:8001/v1")
    train.add_argument("--teacher-edits", action="store_true")
    train.add_argument("--resume", action="store_true")
    evaluate = stages.add_parser("evaluate", help="Freeze the library and score the confirmation set")
    source = evaluate.add_mutually_exclusive_group(required=True)
    source.add_argument("--training", type=Path, help="Audited training directory")
    source.add_argument("--empty", action="store_true", help="No-skill baseline")
    evaluate.add_argument("--checkpoint", type=int, choices=CUTOFFS, default=250)
    evaluate.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    for stage in (train, evaluate):
        stage.add_argument("archive", type=Path)
        stage.add_argument("--student", choices=["qwen", "gemma"], default="qwen")
        stage.add_argument("--manifest", type=Path, required=True)
        stage.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
        stage.add_argument("--output", type=Path, required=True)
        stage.add_argument(
            "--dry-run", action="store_true", help="Print commands without starting inference"
        )
    return p


def main():
    args = parser().parse_args()
    if not __debug__:
        raise SystemExit("Validation requires assertions. Run without -O.")
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]:
        raise SystemExit("Run this script from the DxSkill repository root.")
    os.umask(0o077)

    def run(*items):
        command = [sys.executable, *map(str, items)]
        print(shlex.join(command), flush=True)
        if not getattr(args, "dry_run", False):
            subprocess.run(command, check=True)

    if args.stage == "prepare":
        prepare(args.archive, run)
        return
    if not args.dry_run:
        verified_split(TRAIN if args.stage == "train" else EVAL)
    plan = train_commands(args) if args.stage == "train" else eval_commands(args)
    for command in plan:
        run(*command)


if __name__ == "__main__":
    main()
