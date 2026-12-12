"""Run a fixed split through independent Harness sessions and retain every outcome."""

import argparse
import importlib.metadata
import hashlib
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from ..agent.tools import ObservationRepository
from ..data.archive import CDMArchive, sha256_file
from ..evaluation.diagnosis import score_response, summarize
from ..agent.harness import run_case
from ..agent.skills import verify_snapshot, snapshot
from ..agent.settings import render_prompt
from ..data.validation import validate_split
from .config import load_config


def main() -> None:
    started = time.monotonic()
    started_unix = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.toml"))
    parser.add_argument("--prompt", type=Path, help="Override the system prompt Markdown file")
    parser.add_argument("--split", type=Path, default=Path("data/splits/pilot-seed42.json"))
    parser.add_argument("--partition", choices=["train", "holdout"], required=True)
    parser.add_argument("--limit", type=int, help="Training smoke tests only; holdout always runs all 400")
    parser.add_argument("--endpoints", nargs="+", default=["http://127.0.0.1:8000/v1"])
    parser.add_argument("--workers-per-endpoint", type=int, default=1)
    parser.add_argument("--skills-snapshot", type=Path, help="Frozen version directory containing manifest.json and skills/")
    parser.add_argument("--serving-manifest", type=Path, help="Required for the final holdout run")
    parser.add_argument("--model", help="Override the configured model; also pin --model-revision")
    parser.add_argument("--model-revision", help="Required when selecting another model")
    parser.add_argument("--reasoning-effort", choices=["low", "none"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    settings = config.agent
    if args.model and args.model != settings.model and not args.model_revision:
        parser.error("Pin --model-revision when selecting another model")
    if args.model:
        settings = replace(settings, model=args.model)
    if args.reasoning_effort is not None:
        settings = replace(settings, reasoning_effort=None if args.reasoning_effort == "none" else args.reasoning_effort)
    model_revision = args.model_revision or config.model_revision
    template = args.prompt.read_text(encoding="utf-8") if args.prompt else config.prompt_template
    system_prompt = render_prompt(template, settings)
    prompt_sha256 = hashlib.sha256(system_prompt.encode()).hexdigest()
    skill_manifest = verify_snapshot(args.skills_snapshot) if args.skills_snapshot else None
    skill_mode = "frozen-library" if skill_manifest else "empty-frozen"
    resolved_config = {"agent": asdict(settings), "model_revision": model_revision,
                       "prompt_sha256": prompt_sha256, "skills": skill_mode}
    resolved_bytes = (json.dumps(resolved_config, indent=2) + "\n").encode()
    split = json.loads(args.split.read_text())
    archive = CDMArchive(args.archive)
    validate_split(archive, split)
    cases = split[args.partition]
    if args.partition == "holdout" and (args.limit is not None or len(cases) != 400):
        parser.error("The baseline must include all 400 saved holdout cases")
    if args.partition == "holdout" and args.serving_manifest is None:
        parser.error("Record the serving environment before the holdout run")
    if args.limit is not None:
        if not 0 < args.limit <= len(cases):
            parser.error("Invalid training smoke-test limit")
        cases = cases[:args.limit]
    if len(args.endpoints) > 6 or len(set(args.endpoints)) != len(args.endpoints):
        parser.error("Use one to six distinct endpoints")
    if not 1 <= args.workers_per_endpoint <= 4:
        parser.error("Use one to four workers per endpoint")
    source = Path(__file__).resolve().parents[1]
    source_hashes = {str(p.relative_to(source)): sha256_file(p) for p in sorted(source.rglob("*"))
                     if p.is_file() and "__pycache__" not in p.parts}
    manifest = {"schema_version": 1, "partition": args.partition, "cases": cases,
                "split_sha256": sha256_file(args.split), "archive_sha256": split["archive_sha256"],
                "settings": asdict(settings), "endpoints": args.endpoints,
                "workers_per_endpoint": args.workers_per_endpoint,
                "model_revision": model_revision,
                "prompt_sha256": prompt_sha256,
                "config_sha256": sha256_file(args.config),
                "resolved_config_sha256": hashlib.sha256(resolved_bytes).hexdigest(),
                "source_sha256": source_hashes,
                "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "packages": {p: importlib.metadata.version(p)
                             for p in ["deepseek-harness-sdk", "deepseek-harness-runtime-bin", "mcp"]},
                "metric": "single-final-JSON-primary-diagnosis-v2",
                "skills": skill_mode, "feedback": "none"}
    if skill_manifest:
        manifest["skill_manifest"] = skill_manifest
    if args.serving_manifest:
        manifest["serving"] = json.loads(args.serving_manifest.read_text())
        manifest["serving_manifest_sha256"] = sha256_file(args.serving_manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Resume configuration/source differs from the saved manifest")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output / "config.toml").write_bytes(args.config.read_bytes())
    (args.output / "prompt.md").write_text(system_prompt, encoding="utf-8")
    (args.output / "resolved_config.json").write_bytes(resolved_bytes)
    skill_source = None
    if args.skills_snapshot:
        saved = args.output / "skill-library"
        if not saved.exists():
            snapshot(args.skills_snapshot / "skills", saved)
        if verify_snapshot(saved) != skill_manifest:
            raise ValueError("Saved skill library differs from requested snapshot")
        skill_source = saved / "skills"
    repo = ObservationRepository(archive)

    progress_lock = threading.Lock()

    def worker(endpoint, assigned):
        output = []
        for position, case in assigned:
            directory = args.output / "cases" / f"{position:04d}"
            prediction = directory / "prediction.json"
            if prediction.exists():
                result = json.loads(prediction.read_text())
            else:
                result = run_case(repo.get(case["admission_id"]), directory, endpoint, settings, system_prompt=system_prompt, skill_source=skill_source)
                result["position"] = position
                result["admission_id"] = case["admission_id"]
                result["expected_label"] = case["pathology"]
                result["score"] = score_response(result["final_response"], case["pathology"])
                if result["status"] != "completed":
                    result["score"]["correct"] = False
                prediction.write_text(json.dumps(result, indent=2) + "\n")
            output.append(result)
            # Progress deliberately omits diagnosis and accuracy during the run.
            progress = json.dumps({"position": position, "status": result["status"],
                                   "seconds": result["elapsed_seconds"], "steps": result["steps"]})
            with progress_lock:
                with (args.output / "progress.jsonl").open("a") as stream:
                    stream.write(progress + "\n")
                print(progress, flush=True)
        return output

    assignments = args.endpoints * args.workers_per_endpoint
    with ThreadPoolExecutor(max_workers=len(assignments)) as pool:
        futures = [pool.submit(worker, endpoint, list(enumerate(cases))[i::len(assignments)])
                   for i, endpoint in enumerate(assignments)]
        results = sorted([r for future in futures for r in future.result()], key=lambda r: r["position"])
    if len(results) != len(cases) or len({r["session_id"] for r in results}) != len(cases):
        raise ValueError("Incomplete results or reused sessions")
    summary = summarize(results)
    summary["manifest_sha256"] = sha256_file(manifest_path)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    timing = {"status": "completed", "started_unix": started_unix, "finished_unix": time.time(),
              "wall_seconds": round(time.monotonic() - started, 3),
              "summary_sha256": sha256_file(args.output / "summary.json"),
              "scope": "runner startup, data validation, cases and summary; excludes model startup"}
    if not (args.output / "timing.json").exists():
        (args.output / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
