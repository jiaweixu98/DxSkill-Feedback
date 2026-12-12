"""Inspect saved experiment configuration without exposing patient observations."""

import json
from pathlib import Path


def list_runs(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        summary_path = path.parent / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        rows.append({"run": str(path.parent), "model": manifest["settings"]["model"],
                     "engine_seed": (manifest["serving"].get("engine_seed", 0) if "serving" in manifest else None),
                     "cases": len(manifest["cases"]), "scored_cases": summary.get("cases", 0),
                     "accuracy": summary.get("accuracy"), "skills": manifest.get("skills", "versioned-training-library")})
    return rows


def inspect_run(root: Path, case: int = 0, phase: str = "solve") -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    if not 0 <= case < len(manifest["cases"]):
        raise ValueError("Case position is outside this run")
    phase_manifest = manifest
    while phase_manifest.get("parent") and case < phase_manifest["parent"]["training_cases"]:
        phase_manifest = phase_manifest["parent"]["manifest"]
    learning = manifest.get("experiment") == "sequential-skill-learning"
    directory = root / "steps" / f"{case:04d}" / phase if learning else root / "cases" / f"{case:04d}"
    if not learning and phase != "solve":
        raise ValueError("Baseline runs have no reflection phase")
    patch = json.loads((directory / "patch.yml").read_text())
    prompt = next(p["config"]["personaPrefix"] for p in patch if p.get("id") == "system-prompt")
    tools = None
    skill_loads = []
    with (directory / "events.jsonl").open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # An active run may still be writing its last event.
            if event.get("type") == "request/header" and "tools" in event["data"]["header"]:
                tools = [t["name"] for t in event["data"]["header"]["tools"]]
            if event.get("type") == "tool/call" and event["data"]["name"] == "skill":
                skill_loads.append({"call_id": event["data"]["callId"], "arguments": event["data"]["arguments"]})
    skills = {}
    for phase in ("before", "after"):
        path = directory / f"skills-{phase}/manifest.json"
        skills[phase] = json.loads(path.read_text()) if path.exists() else None
    result_path = directory / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    return {"run": str(root), "case_position": case, "phase": phase,
            "settings": phase_manifest["reflection_settings"] if learning and phase == "reflection" else phase_manifest["settings"],
            "session": {name: result.get(name) for name in ("session_id", "status", "steps", "elapsed_seconds")},
            "model_revision": manifest["model_revision"], "source_commit": phase_manifest["source_commit"],
            "system_prompt": prompt, "exposed_tools": tools,
            "skills": {"mode": manifest.get("skills", "versioned-training-library"), "snapshots": skills, "load_attempts": skill_loads,
                       "working_directory": str(directory / "working-skills")},
            "files": {name: str(directory / name) for name in (
                "prompt.md", "tools.json", "trace.md", "patch.yml", "events.jsonl", "result.json", "prediction.json")},
            "run_files": {name: str(root / name) for name in (
                "manifest.json", "summary.json", "timing.json", "audit.json",
                "config.toml", "prompt.md", "resolved_config.json", "progress.jsonl",
                "steps.json", "checkpoints.json", "index.md", "reflection-prompt.md") if (root / name).exists()}}
