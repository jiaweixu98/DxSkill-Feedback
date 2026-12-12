"""Clinical guideline text supplied with the gold diagnosis of one training case."""

from pathlib import Path

from ..evaluation.diagnosis import LABELS

_DIRECTORY = Path(__file__).resolve().parent / "guidelines"


def guideline_for(label: str) -> str:
    """Return the guideline for this dataset diagnosis and no other condition."""
    if label not in LABELS:
        raise ValueError("No clinical guideline for this dataset diagnosis")
    return (_DIRECTORY / f"{label}.md").read_text(encoding="utf-8")
