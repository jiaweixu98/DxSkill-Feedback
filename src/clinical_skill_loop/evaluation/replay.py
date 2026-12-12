"""Recompute gate decisions from expanded replay sessions, without model calls."""

import json
from dataclasses import asdict

from ..agent.patch import ALLOWED_TOOLS
from ..agent.skills import verify_snapshot
from ..agent.settings import render_prompt, HarnessSettings
from ..experiments.serving import validate_phase_connection
from ..learning.replay import ReplayConfig, select_positions
from .diagnosis import score_response


def audit_gate(root, manifest, step, repository=None, seen_sessions=None):
    """Raise on mismatched selection, skills, scores, or publication decisions."""
    def require(condition, message):
        if not condition:
            raise ValueError(f"Replay audit: {message}")
    def read(path):
        return json.loads(path.read_text())
    directory = root / "steps" / f"{step['position']:04d}"
    replay = directory / "replay"
    plan, decision = read(replay / "plan.json"), read(replay / "decision.json")
    config = ReplayConfig(**manifest["update_gate"])
    positions = select_positions(step["position"], config)
    require(plan["config"] == asdict(config) and plan["position"] == step["position"], "configuration")
    require(plan["positions"] == positions, "case selection")
    require(plan["cases"] == [manifest["cases"][i] for i in positions], "training cases")
    require(plan["settings"] == manifest["settings"] and plan["prompt_sha256"] == manifest["prompt_sha256"], "diagnosis settings")
    require(plan["endpoints"] == manifest["replay_endpoints"], "endpoints")
    selected = read(directory / "reflection/selected.json")
    candidate = verify_snapshot(directory / "reflection/attempts" / selected["validation_id"] / "snapshot")
    parent = verify_snapshot(root / "skills" / f"v{step['version_before']}")
    require(plan["hashes"] == {"parent": parent["tree_sha256"], "candidate": candidate["tree_sha256"]}, "libraries")
    skip = "unchanged-library" if parent == candidate else ("no-earlier-training-patients" if not positions else None)
    require(decision["skipped"] == skip, "skip reason")
    expected = set() if skip else {(i, r, c) for i in positions for r in range(config.repetitions) for c in ("parent", "candidate")}
    actual = [(r["position"], r["repetition"], r["condition"]) for r in decision["sessions"]]
    require(len(actual) == len(expected) and set(actual) == expected, "session coverage")
    totals = {"parent": 0, "candidate": 0}
    sessions = set() if seen_sessions is None else seen_sessions
    for record in decision["sessions"]:
        relative = f"cases/{record['position']:04d}/sample-{record['repetition']}/{record['condition']}"
        require(record["path"] == relative, "session path")
        session = replay / relative
        result = read(session / "result.json")
        require(result["session_id"] not in sessions, "duplicate session")
        sessions.add(result["session_id"])
        require(result["status"] != "error" or result.get("error_type") == "StepBudgetExceeded", "infrastructure failure was scored")
        if repository is not None:
            case = manifest["cases"][record["position"]]
            require(read(session / "observations.json") == repository.get(case["admission_id"]).to_dict(), "patient observations")
        digest = plan["hashes"][record["condition"]]
        require(result["skill_hash_before"] == result["skill_hash_after"] == digest, "frozen session skills")
        require(verify_snapshot(session / "skills-before")["tree_sha256"] == digest, "session snapshot")
        require(verify_snapshot(session / "skills-after")["tree_sha256"] == digest, "session final snapshot")
        index = positions.index(record["position"]) * config.repetitions + record["repetition"]
        require(result["endpoint"] == plan["endpoints"][index % len(plan["endpoints"])] , "worker endpoint")
        validate_phase_connection(read(session / "patch.yml"), result, plan["settings"], result["endpoint"])
        require((session / "prompt.md").read_text() == render_prompt((root / "solve-prompt.md").read_text(), HarnessSettings(**plan["settings"])), "session prompt")
        events = [json.loads(line) for line in (session / "events.jsonl").read_text().splitlines()]
        catalogs = [e["data"]["header"]["tools"] for e in events if e["type"] == "request/header" and "tools" in e["data"]["header"]]
        require(bool(catalogs) and all({t["name"] for t in tools} == ALLOWED_TOOLS for tools in catalogs), "diagnosis tool isolation")
        require(read(session / "tools.json") == catalogs[-1], "saved tools")
        if result["status"] == "completed":
            messages = [e["data"]["message"] for e in events if e["type"] == "assistant/message"]
            require(bool(messages), "final message")
            require("".join(b["text"] for b in messages[-1]["content"] if b["type"] == "text") == result["final_response"], "final response")
        score = score_response(result["final_response"], manifest["cases"][record["position"]]["pathology"])
        correct = result["status"] == "completed" and score["correct"]
        require(record["correct"] == correct and read(session / "replay-score.json") == record, "recomputed score")
        require(record["usage"] == result.get("usage", {}) and record["elapsed_seconds"] == result["elapsed_seconds"], "cost")
        totals[record["condition"]] += correct
    require(decision["correct"] == totals and decision["attempts_per_library"] == len(expected) // 2, "totals")
    require(decision["accepted"] == (totals["candidate"] >= totals["parent"]), "acceptance rule")
    require(all(step["replay_gate"][key] == decision[key] for key in step["replay_gate"]), "step decision")
    require(decision["cumulative_session_seconds"] == sum(r["elapsed_seconds"] for r in decision["sessions"]), "aggregate time")
    require(decision["usage"] == {key: sum(r["usage"].get(key, 0) for r in decision["sessions"]) for key in ("inputTokens", "outputTokens", "totalTokens")}, "aggregate tokens")
    require((step["update_status"] != "rejected") == decision["accepted"], "publication")
    return len(expected)
