"""Paired comparisons of audited frozen libraries across two inference seeds."""

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from clinical_skill_loop.data.archive import sha256_file


def require(value, message):
    if not value:
        raise ValueError(message)


def outcome(row):
    require(not row["correct"] or row["status"] == "completed", "Failed sessions cannot be correct")
    return "correct" if row["correct"] else ("wrong" if row["status"] == "completed" else "failed")


def paired_contrast(before, after):
    require(
        len(before) == len(after) and len(before) > 0, "Paired runs need the same nonempty denominator"
    )
    require(
        [(r["position"], r["label"]) for r in before] == [(r["position"], r["label"]) for r in after],
        "Paired case order or labels differ",
    )
    transitions = Counter(f"{outcome(a)}->{outcome(b)}" for a, b in zip(before, after))
    by_class = {}
    for label in sorted({r["label"] for r in before}):
        pairs = [(a, b) for a, b in zip(before, after) if a["label"] == label]
        net = sum(int(b["correct"]) - int(a["correct"]) for a, b in pairs)
        by_class[label] = {
            "cases": len(pairs),
            "net_correct": net,
            "accuracy_delta_pp": 100 * net / len(pairs),
        }
    return {
        "cases": len(before),
        "accuracy_delta_pp": 100
        * (sum(r["correct"] for r in after) - sum(r["correct"] for r in before))
        / len(before),
        "failed_count_delta": sum(outcome(r) == "failed" for r in after)
        - sum(outcome(r) == "failed" for r in before),
        "outcome_transitions": dict(sorted(transitions.items())),
        "classes": by_class,
    }


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def paired_seeds(before, after, repetitions=5000, bootstrap_seed=20260924):
    require(set(before) == set(after) == {0, 1}, "Both inference seeds are required")
    require(repetitions >= 100, "Use at least 100 bootstrap resamples")
    reference = [(r["position"], r["label"]) for r in before[0]]
    require(bool(reference), "Empty patient comparison")
    for group in (before, after):
        for rows in group.values():
            require(
                [(r["position"], r["label"]) for r in rows] == reference,
                "Patient alignment differs across seeds",
            )
    by_class = defaultdict(list)
    for position, (_, label) in enumerate(reference):
        delta = statistics.mean(
            int(after[seed][position]["correct"]) - int(before[seed][position]["correct"])
            for seed in [0, 1]
        )
        by_class[label].append(delta)
    rng = random.Random(bootstrap_seed)
    bootstrapped = []
    n = len(reference)
    for _ in range(repetitions):
        total = sum(sum(rng.choices(values, k=len(values))) for _, values in sorted(by_class.items()))
        bootstrapped.append(100 * total / n)
    return {
        "patients": n,
        "sessions_per_condition": 2 * n,
        "mean_accuracy_delta_pp": 100 * sum(sum(values) for values in by_class.values()) / n,
        "patient_bootstrap_95_percentile_pp": [
            percentile(bootstrapped, 0.025),
            percentile(bootstrapped, 0.975),
        ],
        "bootstrap_repetitions": repetitions,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_unit": "Patient within pathology stratum, with both inference seeds kept together; fixed class mixture and frozen libraries.",
        "inference_seed_contrasts": {
            str(seed): paired_contrast(before[seed], after[seed]) for seed in [0, 1]
        },
    }


def read_pair(paths, reference):
    groups = {}
    library = None
    for path in paths:
        manifest = json.loads((path / "manifest.json").read_text())
        audit = json.loads((path / "audit.json").read_text())
        require(
            manifest["partition"] == "holdout" and manifest["feedback"] == "none",
            "Expected frozen evaluations on the test set",
        )
        require(
            sha256_file(path / "manifest.json") == audit["manifest_sha256"],
            "Manifest changed since audit",
        )
        require(
            len(manifest["cases"]) == audit["verified_cases"] == audit["unique_sessions"],
            "Partial audit",
        )
        require(audit["patient_overlap"] == audit["skill_changes"] == 0, "Invalid test set or library")
        require(
            len({c["patient_id"] for c in manifest["cases"]}) == len(manifest["cases"]),
            "Repeated patient",
        )
        for key in ["archive_sha256", "cases", "settings", "metric", "model_revision", "prompt_sha256"]:
            require(
                reference.setdefault(key, manifest[key]) == manifest[key], f"Different evaluation {key}"
            )
        tree = manifest.get("skill_manifest", {}).get("tree_sha256", "empty")
        if library is None:
            library = tree
        require(library == tree, "Library changed between inference seeds")
        seed = manifest["serving"]["engine_seed"]
        require(seed not in groups, "Duplicate inference seed")
        rows = []
        for i, case in enumerate(manifest["cases"]):
            name = f"cases/{i:04d}/prediction.json"
            require(
                sha256_file(path / name) == audit["artifact_sha256"][name],
                "Prediction changed since audit",
            )
            pred = json.loads((path / name).read_text())
            require(
                pred["admission_id"] == case["admission_id"]
                and pred["position"] == i
                and pred["expected_label"] == case["pathology"],
                "Case alignment mismatch",
            )
            rows.append(
                {
                    "position": i,
                    "label": case["pathology"],
                    "correct": pred["score"]["correct"],
                    "status": pred["status"],
                }
            )
        groups[seed] = rows
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, nargs=2, required=True)
    p.add_argument("--after", type=Path, nargs=2, required=True)
    p.add_argument("--repetitions", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260924)
    args = p.parse_args()
    reference = {}
    before = read_pair(args.before, reference)
    after = read_pair(args.after, reference)
    print(json.dumps(paired_seeds(before, after, args.repetitions, args.seed), indent=2))


if __name__ == "__main__":
    main()
