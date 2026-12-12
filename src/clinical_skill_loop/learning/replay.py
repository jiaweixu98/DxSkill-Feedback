"""Training-only behavioral gate, independent of reflection and skill formatting.

The controller runs this once on a submitted candidate. Neither the replay cases
nor the gate's scores are returned to the reflection session for another attempt.
"""

import hashlib
import json
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from ..agent.harness import run_case
from ..agent.skills import verify_snapshot
from ..evaluation.diagnosis import score_response
from .state import preserve_incomplete


@dataclass(frozen=True)
class ReplayConfig:
    setting: str = "past-training-replay-v1"
    buffer_size: int = 8
    repetitions: int = 2
    selection_seed: int = 20261001

    def __post_init__(self):
        if self.setting != "past-training-replay-v1":
            raise ValueError("Unknown replay setting")
        for name in ("buffer_size", "repetitions", "selection_seed"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.buffer_size < 1 or self.repetitions < 1 or self.selection_seed < 0:
            raise ValueError("Invalid replay size, repetitions, or seed")

    @classmethod
    def load(cls, path: Path):
        return cls(**tomllib.loads(path.read_text()))


def select_positions(position: int, config: ReplayConfig) -> list[int]:
    """Hash-ranked sample without replacement, using positions, never labels.

    Position is zero-based. The current patient and every future patient are
    excluded by construction, including when the buffer is not yet full.
    """
    if position < 0:
        raise ValueError("Negative training position")
    def rank(previous):
        return hashlib.sha256(f"{config.selection_seed}:{position}:{previous}".encode()).digest()
    return sorted(sorted(range(position), key=rank)[:config.buffer_size])


def write_json(path: Path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_gate(root, *, config, position, training_cases, parent, candidate,
             repository, settings, prompt, endpoints, runner=run_case):
    """Re-score both frozen libraries; retain/resume every individual session.

    One sequential worker owns each endpoint. Alternating parent/candidate order
    avoids always assigning the first call to the parent. Samples are stochastic
    calls, not a claim of request-seed matching or bitwise replayability.
    """
    root = Path(root)
    if not endpoints or len(set(endpoints)) != len(endpoints):
        raise ValueError("Replay needs distinct, nonempty endpoints")
    if not 0 <= position < len(training_cases):
        raise ValueError("Replay position outside training partition")
    libraries = {"parent": Path(parent), "candidate": Path(candidate)}
    hashes = {name: verify_snapshot(path)["tree_sha256"] for name, path in libraries.items()}
    positions = select_positions(position, config)
    plan = {"config": asdict(config), "position": position, "positions": positions,
            "cases": [training_cases[i] for i in positions], "hashes": hashes,
            "settings": asdict(settings), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "endpoints": list(endpoints), "acceptance": "candidate_correct >= parent_correct",
            "sample_order": "position-major, repetition-minor; alternating parent/candidate"}
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise RuntimeError("Saved replay plan differs; refusing to reuse sessions")
    else:
        write_json(plan_path, plan)
    started = time.monotonic()
    tasks = [(i, repetition) for i in positions for repetition in range(config.repetitions)]
    skip = "unchanged-library" if hashes["parent"] == hashes["candidate"] else (
        "no-earlier-training-patients" if not positions else None)

    def worker(worker_index):
        records = []
        for index in range(worker_index, len(tasks), len(endpoints)):
            previous, repetition = tasks[index]
            case = training_cases[previous]
            order = ("parent", "candidate") if index % 2 == 0 else ("candidate", "parent")
            for condition in order:
                directory = root / "cases" / f"{previous:04d}" / f"sample-{repetition}" / condition
                result_path = directory / "result.json"
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                    if result["status"] == "error" and result.get("error_type") != "StepBudgetExceeded":
                        # Keep the failed session expanded, then retry only on an
                        # explicit resume. Never silently retry scored failures.
                        preserve_incomplete(directory)
                        result = runner(repository.get(case["admission_id"]), directory,
                                        endpoints[worker_index], settings, prompt,
                                        skill_source=libraries[condition] / "skills")
                else:
                    preserve_incomplete(directory)
                    result = runner(repository.get(case["admission_id"]), directory,
                                    endpoints[worker_index], settings, prompt,
                                    skill_source=libraries[condition] / "skills")
                if (result["skill_hash_before"] != hashes[condition]
                        or result["skill_hash_after"] != hashes[condition]
                        or result["endpoint"] != endpoints[worker_index]):
                    raise RuntimeError("Replay session has different skills or endpoint")
                # Step-budget exhaustion is a scored failure, as in the main task.
                # Transport/runtime errors halt the experiment, not reward an outage.
                if result["status"] == "error" and result.get("error_type") != "StepBudgetExceeded":
                    raise RuntimeError(f"Replay infrastructure error: inspect {result_path}")
                score = score_response(result["final_response"], case["pathology"])
                correct = result["status"] == "completed" and score["correct"]
                record = {"position": previous, "repetition": repetition, "condition": condition,
                          "path": str(directory.relative_to(root)), "correct": bool(correct),
                          "status": result["status"], "elapsed_seconds": result["elapsed_seconds"],
                          "usage": result.get("usage", {})}
                write_json(directory / "replay-score.json", record)
                records.append(record)
        return records

    records = []
    if not skip:
        with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
            for group in pool.map(worker, range(len(endpoints))):
                records.extend(group)
    records.sort(key=lambda r: (r["position"], r["repetition"], r["condition"]))
    scores = {condition: sum(r["correct"] for r in records if r["condition"] == condition)
              for condition in libraries}
    result = {"accepted": scores["candidate"] >= scores["parent"], "skipped": skip,
              "correct": scores, "attempts_per_library": len(records) // 2,
              "sessions": records, "cumulative_session_seconds": sum(r["elapsed_seconds"] for r in records),
              "invocation_wall_seconds": round(time.monotonic() - started, 3),
              "usage": {key: sum(r["usage"].get(key, 0) for r in records)
                        for key in ("inputTokens", "outputTokens", "totalTokens")}}
    write_json(root / "decision.json", result)
    return result
