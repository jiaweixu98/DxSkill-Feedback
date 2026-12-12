"""Verify historical source after module moves without changing scored behavior."""

import hashlib
import subprocess
from pathlib import Path

from ..data.archive import sha256_file

# These implementations are frozen for the recorded baseline metric.
# Only the explicit import relocation below is allowed for the old file layout.
FROZEN_PATHS = {
    "data.py": "data/archive.py",
    "splits.py": "data/splits.py",
    "clinical.py": "agent/tools.py",
    "clinical_mcp.py": "agent/mcp.py",
    "evaluation.py": "evaluation/diagnosis.py",
}


def relocate_source(name: str, content: bytes) -> bytes:
    if name == "splits.py":
        return content.replace(b"from .data import", b"from .archive import")
    if name == "clinical.py":
        return content.replace(b"from .data import", b"from ..data.archive import")
    if name == "clinical_mcp.py":
        return content.replace(b"from .clinical import", b"from .tools import")
    return content


def recorded_source(manifest: dict, name: str) -> bytes:
    root = Path(__file__).resolve().parents[3]
    content = subprocess.check_output(
        ["git", "show", f"{manifest['source_commit']}:src/clinical_skill_loop/{name}"], cwd=root)
    if hashlib.sha256(content).hexdigest() != manifest["source_sha256"][name]:
        raise ValueError(f"Recorded source differs: {name}")
    return content


def frozen_source_hashes(manifest: dict) -> dict:
    hashes = {}
    for old, current in FROZEN_PATHS.items():
        name = current if current in manifest["source_sha256"] else old
        content = relocate_source(name, recorded_source(manifest, name))
        hashes[current] = hashlib.sha256(content).hexdigest()
    return hashes


def verify_sources(manifest: dict) -> None:
    for name in manifest["source_sha256"]:
        recorded_source(manifest, name)
    root = Path(__file__).resolve().parents[1]
    for name, expected in frozen_source_hashes(manifest).items():
        if sha256_file(root / name) != expected:
            raise ValueError(f"Frozen audit implementation changed: {name}")
