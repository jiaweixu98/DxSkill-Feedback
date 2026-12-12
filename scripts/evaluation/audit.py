"""Verify all saved baseline cases against source data, sessions, and raw traces."""

if not __debug__:
    raise RuntimeError("Run without -O or PYTHONOPTIMIZE; validation requires assertions.")

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from clinical_skill_loop.data.validation import validate_split
from clinical_skill_loop.agent.tools import ObservationRepository
from clinical_skill_loop.data.archive import CDMArchive, sha256_file
from clinical_skill_loop.evaluation.diagnosis import score_response, summarize
from clinical_skill_loop.agent.patch import ALLOWED_TOOLS
from clinical_skill_loop.agent.skills import verify_snapshot
from clinical_skill_loop.evaluation.provenance import verify_sources


def verify_initialization_timeout(result, events):
    """Accept missing input only for an evidenced failure before any model activity."""
    if events:
        return False
    assert result["status"] == "error"
    assert result.get("error_type") == "TimeoutError"
    assert result.get("error", "").startswith("initialize timed out waiting for DeepSeek Harness runtime")
    assert result["final_response"] == "" and result.get("finish_reason") is None
    assert result["steps"] == 0 and result["tool_calls"] == {}
    assert result["usage"] == {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}
    assert result["score"]["correct"] is False
    return True


def verify_rejected_tools(events):
    """Unknown model-generated names are safe only if Harness rejected them."""
    rejected = Counter()
    for event in events:
        if event['type'] != 'tool/call' or event['data']['name'] in ALLOWED_TOOLS:
            continue
        call = event['data']
        results = [e for e in events if e['type'] == 'tool/result'
                   and e['data']['message']['source'].get('callId') == call['callId']]
        assert len(results) == 1, 'Unknown tool must have exactly one rejection'
        result = results[0]['data']
        assert result.get('error', {}).get('code') == 'UNKNOWN_TOOL'
        blocks = result['message']['content']
        assert blocks and all(b['type'] == 'tool-result' and b.get('isError') is True
                              for b in blocks)
        rejected[call['name']] += 1
    return rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--split", type=Path, default=Path("data/splits/pilot-seed42.json"))
    args = parser.parse_args()
    manifest_path = args.run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    split = json.loads(args.split.read_text())
    archive = CDMArchive(args.archive)
    validate_split(archive, split)
    assert manifest["partition"] == "holdout"
    assert manifest["cases"] == split["holdout"] and len(manifest["cases"]) == 400
    assert manifest["split_sha256"] == sha256_file(args.split)
    assert manifest["feedback"] == "none" and manifest["skills"] in {"empty-frozen", "frozen-library"}
    library = verify_snapshot(args.run / "skill-library") if manifest["skills"] == "frozen-library" else None
    if library is not None:
        assert library == manifest["skill_manifest"]
    repo = ObservationRepository(archive)
    verify_sources(manifest)
    saved_prompt = None
    if "prompt_sha256" in manifest:
        assert sha256_file(args.run / "config.toml") == manifest["config_sha256"]
        assert sha256_file(args.run / "prompt.md") == manifest["prompt_sha256"]
        assert sha256_file(args.run / "resolved_config.json") == manifest["resolved_config_sha256"]
        saved_prompt = (args.run / "prompt.md").read_text(encoding="utf-8")
    sessions, results, hashes = set(), [], {}
    initialization_timeouts = []
    tools_by_case = Counter()
    rejected_tools = Counter()
    for position, case in enumerate(manifest["cases"]):
        root = args.run / "cases" / f"{position:04d}"
        result = json.loads((root / "prediction.json").read_text())
        raw = json.loads((root / "result.json").read_text())
        if saved_prompt is not None:
            patch = json.loads((root / "patch.yml").read_text())
            actual_prompt = next(e["config"]["personaPrefix"] for e in patch if e.get("id") == "system-prompt")
            assert actual_prompt == saved_prompt
            assert (root / "prompt.md").read_text(encoding="utf-8") == saved_prompt
        assert all(result[k] == value for k, value in raw.items())
        assert result["position"] == position and result["admission_id"] == case["admission_id"]
        assert result["expected_label"] == case["pathology"]
        assert result["session_id"] not in sessions
        sessions.add(result["session_id"])
        observation = json.loads((root / "observations.json").read_text())
        assert observation == repo.get(case["admission_id"]).to_dict()
        events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
        assert len({e["seq"] for e in events}) == len(events)
        users = [e["data"] for e in events if e["type"] == "user/message"
                 and e["data"].get("source", {}).get("kind") == "user"]
        initialization_timeout = verify_initialization_timeout(result, events)
        if initialization_timeout:
            initialization_timeouts.append(position)
        else:
            assert len(users) == 1
            assert users[0]["content"] == [{"type": "text", "text": "Patient history:\n" + observation["history"]}]
        catalogs = [e["data"]["header"]["tools"] for e in events
                    if e["type"] == "request/header" and "tools" in e["data"]["header"]]
        assert (catalogs or initialization_timeout) and all({t["name"] for t in catalog} == ALLOWED_TOOLS for catalog in catalogs)
        calls = Counter(e["data"]["name"] for e in events if e["type"] == "tool/call")
        assert dict(calls) == result["tool_calls"]
        rejected_tools.update(verify_rejected_tools(events))
        tools_by_case.update(calls.keys())
        assert result["steps"] == sum(e["type"] == "step/start" for e in events)
        if result["status"] == "completed":
            ends = [e for e in events if e["type"] == "turn/end"]
            assert ends[-1]["data"]["reason"]["kind"] == "completed"
            messages = [e["data"]["message"] for e in events if e["type"] == "assistant/message"]
            final_text = "".join(b["text"] for b in messages[-1]["content"] if b["type"] == "text")
            assert final_text == result["final_response"]
        before = json.loads((root / "skills-before/manifest.json").read_text())
        after = json.loads((root / "skills-after/manifest.json").read_text())
        assert before == after
        if library is None:
            assert before["files"] == {}
            assert not list((root / "working-skills").iterdir())
        else:
            assert verify_snapshot(root / "skills-before") == library
            assert verify_snapshot(root / "skills-after") == library
            working = {str(p.relative_to(root / "working-skills")): sha256_file(p)
                       for p in (root / "working-skills").rglob("*") if p.is_file()}
            assert working == library["files"]
        assert result["skill_hash_before"] == result["skill_hash_after"] == before["tree_sha256"]
        score = score_response(result["final_response"], case["pathology"])
        if result["status"] != "completed":
            score["correct"] = False
        assert score == result["score"]
        results.append(result)
        for name in ("prediction.json", "result.json", "events.jsonl", "observations.json", "patch.yml"):
            hashes[f"cases/{position:04d}/{name}"] = sha256_file(root / name)
    computed = summarize(results)
    stored = json.loads((args.run / "summary.json").read_text())
    assert all(stored[k] == value for k, value in computed.items())
    assert stored["manifest_sha256"] == sha256_file(manifest_path)
    audit = {"verified_cases": len(results), "unique_sessions": len(sessions),
             "patient_overlap": 0, "skill_changes": 0, "unexpected_tool_catalogs": 0,
             "initialization_timeout_positions": initialization_timeouts,
             "cases_using_each_tool": dict(tools_by_case), "statuses": stored["statuses"],
             "rejected_unknown_tool_calls": dict(rejected_tools),
             "manifest_sha256": sha256_file(manifest_path), "artifact_sha256": hashes}
    (args.run / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    with (args.run / "case_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["position", "admission_id", "session_id", "expected_label",
                                                   "predicted_label", "correct", "valid_format", "status",
                                                   "steps", "elapsed_seconds", "input_tokens", "output_tokens"])
        writer.writeheader()
        for r in results:
            writer.writerow({**{k: r[k] for k in ["position", "admission_id", "session_id", "expected_label",
                                                   "status", "steps", "elapsed_seconds"]},
                             **{k: r["score"][k] for k in ["predicted_label", "correct", "valid_format"]},
                             "input_tokens": r["usage"]["inputTokens"], "output_tokens": r["usage"]["outputTokens"]})
    print(json.dumps({k: v for k, v in audit.items() if k != "artifact_sha256"}, indent=2))


if __name__ == "__main__":
    main()
