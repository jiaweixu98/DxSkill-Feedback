"""Explicit, small commands for the foundation phase."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .data.archive import CDMArchive, sha256_file
from .agent.inference import smoke_test
from .data.splits import make_split
from .data.extension import extend_training
from .data.validation import validate_split
from .agent.skills import snapshot
from .experiments.inspect import list_runs, inspect_run
from .experiments.config import load_config
from .agent.settings import render_prompt
from .agent.patch import ALLOWED_TOOLS
from dataclasses import asdict


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Manifests must not silently overwrite an earlier experiment decision.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit-data", help="Validate and summarize a local MIMIC-CDM ZIP")
    audit.add_argument("archive", type=Path)
    audit.add_argument("--output", type=Path)
    split = commands.add_parser("split", help="Write a patient-disjoint split manifest")
    split.add_argument("archive", type=Path)
    split.add_argument("--train", type=int, default=100)
    split.add_argument("--holdout", type=int, default=400)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--output", type=Path, required=True)
    extend = commands.add_parser("extend-split", help="Append training patients while preserving the old prefix and test set")
    extend.add_argument("archive", type=Path)
    extend.add_argument("--split", type=Path, required=True)
    extend.add_argument("--train", type=int, required=True)
    extend.add_argument("--output", type=Path, required=True)
    smoke = commands.add_parser("smoke-inference", help="Test a local server with synthetic text")
    smoke.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    smoke.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    skills = commands.add_parser("snapshot-skills", help="Copy a stopped agent's skill library")
    skills.add_argument("source", type=Path)
    skills.add_argument("destination", type=Path)
    config = commands.add_parser("inspect-config", help="Show the current resolved prompt, budgets, and tool catalog")
    config.add_argument("--config", type=Path, default=Path("configs/baseline.toml"))
    config.add_argument("--prompt", type=Path, help="Override the configured prompt file")
    listing = commands.add_parser("list-runs", help="List saved models, seeds, scores, and skill modes")
    listing.add_argument("--root", type=Path, default=Path("runs"))
    inspect = commands.add_parser("inspect-run", help="Show the actual prompt, tools, skills, and log paths for a saved case")
    inspect.add_argument("run", type=Path)
    inspect.add_argument("--case", type=int, default=0, help="Zero-based case position")
    inspect.add_argument("--phase", choices=["solve", "reflection"], default="solve")
    args = parser.parse_args()
    if args.command == "inspect-config":
        config = load_config(args.config)
        template = args.prompt.read_text(encoding="utf-8") if args.prompt else config.prompt_template
        result = {"settings": asdict(config.agent), "model_revision": config.model_revision,
                  "system_prompt": render_prompt(template, config.agent),
                  "exposed_tools": sorted(ALLOWED_TOOLS), "skills": "empty-frozen"}
    elif args.command == "list-runs":
        result = list_runs(args.root)
    elif args.command == "inspect-run":
        result = inspect_run(args.run, args.case, args.phase)
    elif args.command == "audit-data":
        result = CDMArchive(args.archive).audit()
        if args.output:
            write_json(args.output, result)
    elif args.command == "split":
        result = make_split(CDMArchive(args.archive).index(), args.train, args.holdout, args.seed)
        result["archive_sha256"] = sha256_file(args.archive)
        write_json(args.output, result)
        result = {"manifest": str(args.output), "seed": args.seed,
                  "class_counts": {s: dict(Counter(c["pathology"] for c in result[s]))
                                   for s in ("train", "holdout")}}
    elif args.command == "extend-split":
        archive = CDMArchive(args.archive)
        original = json.loads(args.split.read_text())
        validate_split(archive, original)
        result = extend_training(archive.index(), original, args.train)
        result["extension"]["original_split_sha256"] = sha256_file(args.split)
        validate_split(archive, result)
        write_json(args.output, result)
        result = {"manifest": str(args.output), "train": len(result["train"]), "holdout": len(result["holdout"]),
                  "inherited_training_cases": len(original["train"]), "patient_overlap": 0}
    elif args.command == "snapshot-skills":
        result = snapshot(args.source, args.destination)
    else:
        result = smoke_test(args.base_url, args.model)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
