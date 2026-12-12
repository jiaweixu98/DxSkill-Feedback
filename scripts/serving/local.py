"""Select a pinned server profile, or check and record the live local replica."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from clinical_skill_loop.experiments.config import load_config

PROFILES = {
    "qwen": ("configs/learning.toml", "hermes", "none"),
    "gemma": ("configs/gemma/learning.toml", "gemma4", "gemma4"),
    "teacher": ("configs/personalized-teacher-native.toml", "qwen3_xml", "qwen3"),
}


def settings(profile, stage, gpus, port, seed):
    path, tool, reasoning = PROFILES[profile]
    config = load_config(Path(path))
    thinking = config.agent.reasoning_effort is not None
    if stage == "eval" and profile == "teacher":
        raise ValueError("The teacher is only used during training")
    return {
        "GPU_IDS": gpus,
        "PORT": str(port),
        "ENGINE_SEED": str(seed),
        "MODEL_NAME": config.agent.model,
        "MODEL_REVISION": config.model_revision,
        "TOOL_PARSER": tool,
        "REASONING_PARSER": reasoning,
        "MAX_MODEL_LEN": "65536" if stage == "learn" else "32768",
        "MAX_NUM_SEQS": "1" if stage == "learn" else "4",
        "CHAT_TEMPLATE_KWARGS": json.dumps({"enable_thinking": thinking}),
        "GENERATION_OVERRIDES": json.dumps({"temperature": 1.0, "top_p": 0.95, "top_k": 20}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["serve", "record"])
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--stage", choices=["learn", "eval"], required=True)
    parser.add_argument("--gpu-ids", required=True, help="One replica, e.g. 0 or 0,1")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--output", type=Path, help="New private directory for the recorded replica")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[2]:
        parser.error("Run from the DxSkill checkout root")
    os.umask(0o077)
    port = args.port or (8001 if args.profile == "teacher" else 8000)
    options = settings(args.profile, args.stage, args.gpu_ids, port, args.seed)
    if args.action == "serve":
        if args.output:
            parser.error("Use --output only with record")
        command = ["bash", "scripts/serving/launch.sh"]
        if args.dry_run:
            command.append("--dry-run")
        env = {**os.environ, **options}
        env.pop("MODEL_PATH", None)
        os.execvpe("bash", command, env)
    if args.output is None or args.dry_run:
        parser.error("record requires a new --output directory and a running server")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    model = options["MODEL_NAME"]
    identity = {"model": model, "revision": options["MODEL_REVISION"]}
    (root / "model.json").write_text(json.dumps(identity, indent=2) + "\n")
    subprocess.run(
        [
            sys.executable,
            "scripts/serving/check.py",
            "--model",
            model,
            "--endpoint",
            f"http://127.0.0.1:{port}/v1",
            "--output",
            root / "validation.json",
            "--concurrency",
            options["MAX_NUM_SEQS"],
        ],
        check=True,
    )
    command = [
        sys.executable,
        "scripts/serving/record.py",
        "--model",
        model,
        "--model-manifest",
        root / "model.json",
        "--validation",
        root / "validation.json",
        "--output",
        root / "serving.json",
        "--engine-seed",
        str(args.seed),
        "--gpu-ids",
        args.gpu_ids,
    ]
    if args.profile != "teacher":
        command.append("--no-thinking")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
