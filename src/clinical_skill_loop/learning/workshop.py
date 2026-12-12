"""Agent-facing candidate validation and explicit submission within reflection."""

import hashlib
import json
import re
from pathlib import Path

from ..agent.skills import snapshot, verify_snapshot
from .feedback import evidence_was_read, loaded_native_skills
from .library import apply_proposal, library_stats
from .validation import validate_runtime


class SkillWorkshop:
    """Keep all attempts; expose errors for repair without touching active skills."""

    def __init__(self, context: dict, root: Path):
        self.context = context
        self.root = root
        self.attempts = root / "attempts"
        self.attempts.mkdir(exist_ok=True)

    def check_loaded_skills(self, proposal: dict) -> None:
        if self.context.get("skill_interface") != "native-v1":
            return
        manifest = verify_snapshot(self.root / "source-skills")
        current = {p.relative_to(self.context["library"]).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in Path(self.context["library"]).rglob("*") if p.is_file()}
        if current != manifest["files"]:
            raise ValueError("Source library changed since reflection started")
        existing = {p.parent.name for p in Path(self.context["library"]).glob("*/SKILL.md")}
        needed = {c["name"] for c in proposal["changes"]} & existing
        missing = needed - loaded_native_skills(self.root / "events.jsonl")
        if missing:
            raise ValueError(f"Load existing skills with skill(name) before changing them: {sorted(missing)}")

    def validate_skills(self, proposal: dict) -> dict:
        if (self.root / "selected.json").exists():
            return {"status": "error", "error": "A proposal has already been submitted for this reflection"}
        attempt_id = f"attempt-{len(list(self.attempts.iterdir())) + 1:04d}"
        directory = self.attempts / attempt_id
        directory.mkdir()
        (directory / "proposal.json").write_text(json.dumps(proposal, indent=2) + "\n")
        try:
            apply_proposal(Path(self.context["library"]), directory / "candidate", proposal)
            self.check_loaded_skills(proposal)
            validation = validate_runtime(directory / "candidate", directory / "runtime")
            manifest = snapshot(directory / "candidate", directory / "snapshot")
            result = {"status": "passed", "validation_id": attempt_id,
                      "tree_sha256": manifest["tree_sha256"], "runtime": validation,
                      "library_before": library_stats(Path(self.context["library"])),
                      "library_after": library_stats(directory / "candidate"),
                      "rationale_provided": "rationale" in proposal,
                      "next_action": "Call submit_skills with this validation_id, or validate a revised proposal."}
        except (ValueError, TypeError, KeyError, OSError) as exc:
            result = {"status": "failed", "validation_id": attempt_id,
                      "error_type": type(exc).__name__, "error": str(exc),
                      "next_action": "Correct the proposal and call validate_skills again."}
        (directory / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    def submit_skills(self, validation_id: str) -> dict:
        if (self.root / "selected.json").exists():
            return {"status": "error", "error": "A proposal has already been submitted"}
        if not re.fullmatch(r"attempt-[0-9]{4,}", validation_id):
            return {"status": "error", "error": "Invalid validation_id; call validate_skills first"}
        directory = self.attempts / validation_id
        validation_path = directory / "validation.json"
        if not validation_path.exists():
            return {"status": "error", "error": "Unknown validation_id"}
        validation = json.loads(validation_path.read_text())
        if validation["status"] != "passed":
            return {"status": "error", "error": "This candidate failed validation; repair and validate it again"}
        position = len(self.context["cases"]) - 1
        length = len((Path(self.context["cases"][-1]) / "trajectory.json").read_text(encoding="utf-8"))
        native = self.context.get("skill_interface") == "native-v1"
        if not evidence_was_read(self.root / "access.jsonl", position, length, require_library=not native):
            return {"status": "error", "error": "Read every page of the current trajectory"
                    + (" before submitting" if native else " and read_library before submitting")}
        try:
            self.check_loaded_skills(json.loads((directory / "proposal.json").read_text()))
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
        manifest = verify_snapshot(directory / "snapshot")
        if manifest["tree_sha256"] != validation["tree_sha256"]:
            return {"status": "error", "error": "Candidate content changed after validation"}
        selected = {"validation_id": validation_id, "tree_sha256": manifest["tree_sha256"]}
        with (self.root / "selected.json").open("x") as stream:
            stream.write(json.dumps(selected, indent=2) + "\n")
        return {"status": "submitted", **selected,
                "next_action": "Finish the reflection with a brief explanation. The controller publishes after this session completes."}
