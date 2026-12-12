"""Extend a saved training split without moving its prefix or held-out patients."""

from .splits import make_split


def extend_training(cases, original: dict, total_train: int) -> dict:
    """Continue the original seeded patient order beyond its frozen holdout block."""
    previous = original["train"]
    if total_train <= len(previous):
        raise ValueError("The extended training size must exceed the original size")
    patient_count = len({case.patient_id for case in cases})
    ordered = make_split(cases, len(previous), patient_count - len(previous), original["seed"])
    holdout_count = len(original["holdout"])
    if ordered["train"] != previous or ordered["holdout"][:holdout_count] != original["holdout"]:
        raise ValueError("Saved split does not match the original seeded sampling order")
    remaining = ordered["holdout"][holdout_count:]
    additional = total_train - len(previous)
    if additional > len(remaining):
        raise ValueError("Not enough unused patients to extend training")
    return {**original, "strategy": "extend-original-order-with-fixed-training-prefix-and-holdout",
            "train": previous + remaining[:additional],
            "unused_patient_count": len(remaining) - additional,
            "extension": {"original_training_cases": len(previous), "added_training_cases": additional,
                          "selection": "continue original seeded patient order after frozen holdout block"}}
