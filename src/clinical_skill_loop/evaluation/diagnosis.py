"""Predeclared primary-diagnosis metric; distinct from upstream's full evaluator."""

import json
import math
import re
from collections import Counter

LABELS = ("appendicitis", "cholecystitis", "diverticulitis", "pancreatitis")


def score_response(response: str, expected: str) -> dict:
    if expected not in LABELS:
        raise ValueError("Unknown reference cohort")
    text = response.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    elif text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
    strict = True
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        strict = False
        # Training-side tests showed brief prose before an otherwise valid final
        # JSON answer. Extract exactly one answer object, never score the prose.
        decoder = json.JSONDecoder()
        candidates = []
        for position, char in enumerate(text):
            if char != "{":
                continue
            try:
                candidate, end = decoder.raw_decode(text, position)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and {"diagnosis", "treatment"} <= candidate.keys():
                candidates.append((candidate, end))
        if len(candidates) != 1 or text[candidates[0][1]:].strip() not in {"", "```"}:
            return {"valid_format": False, "strict_format": False, "correct": False, "predicted_label": None}
        value = candidates[0][0]
    if (not isinstance(value, dict) or set(value) != {"diagnosis", "treatment"}
            or not all(isinstance(v, str) and v.strip() for v in value.values())):
        return {"valid_format": False, "strict_format": False, "correct": False, "predicted_label": None}
    diagnosis = value["diagnosis"].lower()
    matches = [label for label in LABELS if re.search(r"\b" + label + r"\b", diagnosis)]
    # Conservative handling: negated diagnoses and differentials receive no match.
    negated = re.search(r"\b(no|not|without|unlikely|ruled out|rule out|versus|vs|or)\b", diagnosis)
    predicted = matches[0] if len(matches) == 1 and not negated else None
    return {"valid_format": True, "strict_format": strict, "correct": predicted == expected,
            "predicted_label": predicted, "diagnosis": value["diagnosis"]}


def summarize(results: list[dict]) -> dict:
    n = len(results)
    if not n:
        raise ValueError("Cannot summarize an empty run")
    correct = sum(r["score"]["correct"] for r in results)
    p = correct / n
    z = 1.959963984540054
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    by_class = {}
    for label in LABELS:
        rows = [r for r in results if r["expected_label"] == label]
        hits = sum(r["score"]["correct"] for r in rows)
        by_class[label] = {"n": len(rows), "correct": hits, "accuracy": hits / len(rows) if rows else None}
    return {"cases": n, "correct": correct, "accuracy": p,
            "accuracy_wilson_95": [center - radius, center + radius],
            "macro_accuracy": sum(v["accuracy"] for v in by_class.values()
                                  if v["accuracy"] is not None) / sum(v["n"] > 0 for v in by_class.values()),
            "by_class": by_class,
            "statuses": dict(Counter(r["status"] for r in results)),
            "invalid_format": sum(not r["score"]["valid_format"] for r in results),
            "non_strict_format": sum(not r["score"].get("strict_format", False) for r in results),
            "mean_steps": sum(r["steps"] for r in results) / n,
            "mean_case_seconds": sum(r["elapsed_seconds"] for r in results) / n,
            "tool_calls": dict(sum((Counter(r.get("tool_calls", {})) for r in results), Counter())),
            "tokens": {k: sum(r["usage"][k] for r in results)
                       for k in ("inputTokens", "outputTokens", "totalTokens")},
            "skill_changes": sum(r["skill_hash_before"] != r["skill_hash_after"] for r in results)}
