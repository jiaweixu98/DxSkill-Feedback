"""Deterministic publication policies, independent of feedback and reflection."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from ..agent.skills import verify_snapshot
from .library import publish


@dataclass(frozen=True)
class PublicationPolicy:
    mode: str = "all-cases"

    def __post_init__(self):
        if self.mode not in {"all-cases", "correct-cases"}:
            raise ValueError("Publication mode must be all-cases or correct-cases")

    @classmethod
    def load(cls, path: Path):
        return cls(**tomllib.loads(path.read_text()))

    def decision(self, status: str, correct: bool, changed: bool) -> dict:
        if type(correct) is not bool or type(changed) is not bool:
            raise ValueError("Publication inputs must contain Boolean score and change flags")
        eligible = self.mode == "all-cases" or (status == "completed" and correct)
        return {"mode": self.mode, "eligible": eligible, "changed": changed,
                "blocked": changed and not eligible}


def publish_candidate(candidate: Path, versions: Path, version: int,
                      policy: PublicationPolicy, *, solve_status: str, correct: bool):
    """Keep blocked proposals inspectable without creating a library version."""
    before = verify_snapshot(versions / f"v{version}")
    proposed = verify_snapshot(candidate)
    decision = policy.decision(solve_status, correct, proposed != before)
    if decision["blocked"]:
        return version, before, "blocked", decision
    new_version, manifest = publish(candidate / "skills", versions, version)
    status = "accepted" if new_version != version else "unchanged"
    return new_version, manifest, status, decision


def audit_publication(policy: PublicationPolicy, step: dict, solve_status: str,
                      correct: bool, changed: bool) -> None:
    """Check recorded decisions against independently rescored diagnosis results."""
    expected = policy.decision(solve_status, correct, changed)
    if step.get("publication_policy") != expected:
        raise ValueError("Publication policy decision differs from scored evidence")
    status = "blocked" if expected["blocked"] else "accepted" if changed else "unchanged"
    if step["update_status"] != status:
        raise ValueError("Update status violates publication policy")
    if step["version_after"] != step["version_before"] + (status == "accepted"):
        raise ValueError("Skill version violates publication policy")
