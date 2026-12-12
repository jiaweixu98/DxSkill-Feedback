"""Deterministic patient-disjoint sampling, independent of clinical text and outcomes."""

import random
from collections import defaultdict
from dataclasses import asdict

from .archive import CaseIndex


def make_split(cases: list[CaseIndex], train: int, holdout: int, seed: int) -> dict:
    """Sample one admission per patient, then sample train and holdout uniformly.

    This is deliberately not stratified. Preserve the manifest and report class
    counts; do not reselect a split after observing model performance.
    """
    if train <= 0 or holdout <= 0:
        raise ValueError("Train and holdout sizes must be positive")
    if len({c.admission_id for c in cases}) != len(cases):
        raise ValueError("Admission IDs must be unique")
    groups = defaultdict(list)
    for case in sorted(cases, key=lambda c: c.admission_id):
        if not case.patient_id:
            raise ValueError("Patient IDs are required")
        groups[case.patient_id].append(case)
    rng = random.Random(seed)
    representatives = [rng.choice(groups[p]) for p in sorted(groups)]
    if train + holdout > len(representatives):
        raise ValueError("Not enough distinct patients for requested split")
    rng.shuffle(representatives)
    return {
        "schema_version": 1,
        "seed": seed,
        "strategy": "uniform-patients-one-random-admission-per-patient",
        "train": [asdict(c) for c in representatives[:train]],
        "holdout": [asdict(c) for c in representatives[train:train + holdout]],
        "unused_patient_count": len(representatives) - train - holdout,
        "excluded_repeat_admissions": len(cases) - len(representatives),
    }
