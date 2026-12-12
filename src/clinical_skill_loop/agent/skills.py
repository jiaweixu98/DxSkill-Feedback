"""Capture a stopped agent's skill tree independently of conversations and traces."""

import hashlib
import json
from pathlib import Path


def snapshot(source: Path, destination: Path) -> dict:
    """Create a new snapshot directory; the caller must stop writers first.

    This preserves bytes and checksums, not Harness skill-format validity or
    OS-enforced immutability. Keep snapshots outside the agent's filesystem.
    """
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Source must be a real directory")
    source = source.resolve()
    destination = destination.resolve()
    if destination == source or source in destination.parents:
        raise ValueError("Snapshot destination must be outside the source tree")
    contents = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError("Skill snapshots cannot contain symlinks")
        if path.is_file():
            contents[path.relative_to(source).as_posix()] = path.read_bytes()
        elif not path.is_dir():
            raise ValueError("Skill snapshots require regular files")
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    manifest = {"schema_version": 1, "tree_sha256": digest, "files": hashes}
    destination.mkdir(parents=True, exist_ok=False)
    root = destination / "skills"
    root.mkdir()
    for name, raw in contents.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    # Written last: its presence marks a completed snapshot.
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_snapshot(root: Path) -> dict:
    """Verify every saved file and reject extra files or links before reuse."""
    manifest = json.loads((root / "manifest.json").read_text())
    source = root / "skills"
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Invalid snapshot directory")
    files = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise ValueError("Invalid snapshot entry")
        if path.is_file():
            files[path.relative_to(source).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if manifest != {"schema_version": 1, "tree_sha256": digest, "files": files}:
        raise ValueError("Skill snapshot content differs from its manifest")
    return manifest
