"""Preserve a completed parent run and recover committed sequential steps."""

import json
import shutil
from pathlib import Path

from ..agent.skills import verify_snapshot
from ..data.archive import sha256_file
from ..evaluation.provenance import verify_sources


def parent_state(parent: Path, cases: list[dict], settings: dict, revision: str, prompt: str) -> dict:
    parent = parent.resolve()
    manifest = json.loads((parent / "manifest.json").read_text())
    summary = json.loads((parent / "summary.json").read_text())
    audit = json.loads((parent / "audit.json").read_text())
    count = summary["training_cases"]
    planned = manifest["cases"]
    shared = min(len(planned), len(cases))
    if not 0 < count <= len(planned) or count >= len(cases) or planned[:shared] != cases[:shared]:
        raise ValueError("Continuation must preserve the parent training order and committed prefix")
    if audit["verified_training_cases"] != count or audit["manifest_sha256"] != sha256_file(parent / "manifest.json"):
        raise ValueError("A completed, matching parent audit is required")
    if manifest["settings"] != settings or manifest["model_revision"] != revision:
        raise ValueError("Continuation must preserve the solver model and budgets")
    if (parent / "solve-prompt.md").read_text() != prompt:
        raise ValueError("Continuation must preserve the diagnosis prompt")
    verify_sources(manifest)
    for relative, digest in audit["artifact_sha256"].items():
        if sha256_file(parent / relative) != digest:
            raise ValueError(f"Parent artifact changed: {relative}")
    for version in range(summary["skill_versions"] + 1):
        verify_snapshot(parent / f"skills/v{version}")
    return {"path": str(parent), "training_cases": count, "version": summary["skill_versions"],
            "manifest": manifest, "manifest_sha256": sha256_file(parent / "manifest.json"),
            "audit_sha256": sha256_file(parent / "audit.json"),
            "previous_reflection_settings": manifest["reflection_settings"]}


def inherit(parent: Path, root: Path) -> None:
    """Copy evidence and skill snapshots; omit regenerable runtime environments."""
    for name in ("steps", "skills"):
        shutil.copytree(parent / name, root / name,
                        ignore=shutil.ignore_patterns(".runtime", "home", "workspace"))
    for name in ("manifest.json", "summary.json", "audit.json"):
        shutil.copyfile(parent / name, root / ("parent-" + name))
    shutil.copyfile(parent / "steps.json", root / "steps.json")


def committed_steps(root: Path) -> list[dict]:
    """Per-step commit records are authoritative if the aggregate index was interrupted."""
    steps = []
    for path in sorted((root / "steps").glob("*/step.json")):
        step = json.loads(path.read_text())
        if step["position"] != len(steps):
            raise ValueError("Committed training steps must form a contiguous prefix")
        if steps and step["version_before"] != steps[-1]["version_after"]:
            raise ValueError("Broken skill-version chain")
        expected = verify_snapshot(root / f"skills/v{step['version_after']}")
        if expected["tree_sha256"] != step["tree_sha256"]:
            raise ValueError("Committed step refers to a changed skill library")
        steps.append(step)
    return steps


def preserve_incomplete(directory: Path) -> None:
    """Retain a crashed phase before retrying it in a new session."""
    if not directory.exists():
        return
    attempts = directory.parent / "interrupted"
    attempts.mkdir(exist_ok=True)
    destination = attempts / f"{directory.name}-{len(list(attempts.iterdir())) + 1:04d}"
    directory.rename(destination)
