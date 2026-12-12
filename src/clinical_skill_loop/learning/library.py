"""Validate skill proposals and publish content-addressed, immutable snapshots."""

import json
import re
import tempfile
from pathlib import Path

from ..agent.skills import snapshot, verify_snapshot

MAX_SKILLS = 12
def library_stats(source: Path) -> dict:
    files = list(source.glob("*/SKILL.md"))
    return {"skill_count": len(files), "total_bytes": sum(p.stat().st_size for p in files),
            "max_skills": MAX_SKILLS, "remaining_slots": max(0, MAX_SKILLS - len(files))}



def apply_proposal(source: Path, destination: Path, proposal: dict) -> None:
    """Stage a validated proposal. Never modify the source library."""
    if not isinstance(proposal, dict):
        raise ValueError("proposal must be an object with changes and optional rationale")
    missing = {"changes"} - set(proposal)
    extra = set(proposal) - {"rationale", "changes"}
    if missing or extra:
        raise ValueError("proposal requires changes; rationale is optional. "
                         f"Missing fields: {sorted(missing)}; remove extra fields: {sorted(extra)}. "
                         "Return the corrected object under the proposal argument.")
    if "rationale" in proposal and not isinstance(proposal["rationale"], str):
        raise ValueError("rationale must be a string when provided")
    changes = proposal["changes"]
    if not isinstance(changes, list) or len(changes) > MAX_SKILLS * 2:
        raise ValueError("Invalid changes list")
    contents = {p.parent.name: p.read_text(encoding="utf-8") for p in source.glob("*/SKILL.md")}
    seen = set()
    for change in changes:
        if not isinstance(change, dict):
            raise ValueError("Each change must be an object")
        name = change.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or len(name) > 64:
            raise ValueError("Invalid skill name")
        if name in seen:
            raise ValueError("Duplicate skill change")
        seen.add(name)
        if change.get("action") == "delete" and set(change) == {"action", "name"}:
            if name not in contents:
                raise ValueError("Cannot delete a missing skill")
            del contents[name]
        elif change.get("action") == "upsert" and set(change) == {"action", "name", "description", "body"}:
            description, body = change["description"], change["body"]
            if not isinstance(description, str):
                raise ValueError(f"Skill {name}: description must be a string")
            length = len(description.strip())
            if not 1 <= length <= 500:
                raise ValueError(f"Skill {name}: description has {length} characters; "
                                 "expected 1-500. Edit description, not body, then validate again.")
            if not isinstance(body, str) or not body.strip() or body.lstrip().startswith("---"):
                raise ValueError("Provide a nonempty Markdown body without frontmatter")
            contents[name] = (f"---\nname: {name}\ndescription: {json.dumps(description.strip(), ensure_ascii=True)}\n---\n\n"
                              + body.strip() + "\n")
        else:
            raise ValueError("Invalid skill operation")
    if len(contents) > MAX_SKILLS:
        raise ValueError(f"Candidate has {len(contents)} skills; maximum is {MAX_SKILLS}. "
                         "Revise an existing skill or include a deletion in the same proposal.")
    destination.mkdir(parents=True, exist_ok=False)
    for name, body in contents.items():
        directory = destination / name
        directory.mkdir()
        (directory / "SKILL.md").write_text(body, encoding="utf-8")


def publish(staged: Path, versions: Path, current: int) -> tuple[int, dict]:
    """Increment the version only when the validated content actually changed."""
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=versions) as temporary:
        candidate = Path(temporary) / "snapshot"
        manifest = snapshot(staged, candidate)
        previous = verify_snapshot(versions / f"v{current}")
        if manifest == previous:
            return current, manifest
        destination = versions / f"v{current + 1}"
        if destination.exists():
            if verify_snapshot(destination) != manifest:
                raise ValueError("Existing next version differs from recovered publication")
        else:
            candidate.rename(destination)
        return current + 1, manifest
