"""Read completed baseline artifacts with consistent provenance checks."""

import json
from pathlib import Path

from ..data.archive import sha256_file


def read_run(root: Path) -> tuple[dict, dict, dict]:
    """Require a matching 400-case audit and timer before reporting results."""
    def read(name: str) -> dict:
        return json.loads((root / name).read_text())

    manifest, summary, audit, timing = map(
        read, ("manifest.json", "summary.json", "audit.json", "timing.json"))
    if not (summary["cases"] == audit["verified_cases"] == audit["unique_sessions"] == 400):
        raise ValueError("A complete 400-case audit with unique sessions is required")
    if not (audit["manifest_sha256"] == summary["manifest_sha256"] ==
            sha256_file(root / "manifest.json")):
        raise ValueError("Manifest does not match the summary and audit")
    if timing["status"] != "completed" or timing["summary_sha256"] != sha256_file(root / "summary.json"):
        raise ValueError("Completed timing record must match the summary")
    return manifest, summary, timing
