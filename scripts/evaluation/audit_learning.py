"""Verify a completed sequential learning run and every skill publication."""

if not __debug__:
    raise RuntimeError("Run without -O or PYTHONOPTIMIZE")

import argparse
import json
import tempfile
import tomllib
from dataclasses import asdict
from pathlib import Path

from clinical_skill_loop.agent.settings import render_prompt, HarnessSettings
from clinical_skill_loop.agent.skills import snapshot, verify_snapshot
from clinical_skill_loop.agent.tools import ObservationRepository
from clinical_skill_loop.data.archive import CDMArchive, sha256_file
from clinical_skill_loop.data.validation import validate_split
from clinical_skill_loop.evaluation.diagnosis import score_response, summarize
from clinical_skill_loop.evaluation.provenance import verify_sources
from clinical_skill_loop.evaluation.replay import audit_gate
from clinical_skill_loop.learning.replay import ReplayConfig
from clinical_skill_loop.learning.publication import PublicationPolicy, audit_publication
from clinical_skill_loop.experiments.learning import checkpoint_plan
from clinical_skill_loop.experiments.config import ExperimentConfig
from clinical_skill_loop.experiments.serving import validate_serving, validate_phase_connection
from clinical_skill_loop.learning.feedback import FEEDBACK_MODES, trajectory, evidence_was_read, loaded_native_skills
from clinical_skill_loop.learning.library import apply_proposal
from clinical_skill_loop.learning.reflection import REFLECTION_TOOLS
from clinical_skill_loop.learning.teacher import TOOLS as TEACHER_TOOLS, validate_advice
from clinical_skill_loop.agent.patch import ALLOWED_TOOLS
if __package__:
    from .initialization import verify_unstarted_session
else:
    from initialization import verify_unstarted_session


def read(path):
    return json.loads(path.read_text())


def validate_context_paths(context, recorded_root, position, version):
    """Validate original absolute references without rewriting relocated evidence."""
    assert [Path(p) for p in context["cases"]] == [
        recorded_root / "steps" / f"{i:04d}/solve" for i in range(position + 1)]
    assert Path(context["library"]) == recorded_root / f"skills/v{version}/skills"



def reflection_tools(context):
    if context.get("skill_interface") == "native-v1":
        return REFLECTION_TOOLS
    return (REFLECTION_TOOLS - {"skill"}) | {"mcp__feedback__read_library"}


def audit_reflection_reads(reflection, source, proposal, position, length, *, native):
    assert evidence_was_read(reflection / "access.jsonl", position, length,
                             require_library=not native)
    if native:
        # Use relocated paths while keeping the archived context unchanged.
        original = verify_snapshot(reflection / "source-skills")
        assert verify_snapshot(reflection / "skills-before") == original
        assert verify_snapshot(reflection / "skills-after") == original
        with tempfile.TemporaryDirectory() as temporary:
            assert snapshot(source, Path(temporary) / "source") == original
        existing = {p.parent.name for p in source.glob("*/SKILL.md")}
        required = {c["name"] for c in proposal["changes"]} & existing
        assert required <= loaded_native_skills(reflection / "events.jsonl")
    else:
        # Accepted historical proposals must still satisfy the old schema.
        assert set(proposal) == {"rationale", "changes"}
        assert isinstance(proposal["rationale"], str) and proposal["rationale"].strip()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--split", type=Path, default=Path("data/splits/pilot-seed42.json"))
    parser.add_argument("--partial", action="store_true", help="Audit a deliberately paused contiguous training prefix")
    parser.add_argument("--recorded-root", type=Path,
                        help="Original absolute run root when auditing a relocated, unchanged artifact copy")
    args = parser.parse_args()
    root = args.run.resolve()
    recorded_root = args.recorded_root.resolve() if args.recorded_root else root
    manifest, steps = read(root / "manifest.json"), read(root / "steps.json")
    assert manifest["feedback"] in FEEDBACK_MODES
    archive, split = CDMArchive(args.archive), read(args.split)
    validate_split(archive, split)
    verify_sources(manifest)
    if manifest.get("schema_version", 1) >= 2:
        def saved_config(name, prompt, settings):
            raw = tomllib.loads((root / name).read_text())
            values = dict(raw["agent"])
            if values["reasoning_effort"] == "none":
                values["reasoning_effort"] = None
            agent = HarnessSettings(**values)
            assert asdict(agent) == settings
            return ExperimentConfig(agent, raw["model_revision"], (root / prompt).read_text())
        solve_config = saved_config("config.toml", "solve-prompt.md", manifest["settings"])
        feedback_config = saved_config("feedback.toml", "reflection-prompt.md", manifest["reflection_settings"])
        assert solve_config.model_revision == manifest["model_revision"]
        validate_serving(manifest["serving"], solve_config, manifest["endpoint"])
        validate_serving(manifest["reflection_serving"], feedback_config, manifest["reflection_endpoint"])
        assert feedback_config.model_revision == manifest["reflection_model_revision"]
    assert manifest["partition"] == "train"
    assert manifest["cases"] == split["train"][:len(manifest["cases"])]
    assert 0 < len(steps) <= len(manifest["cases"])
    if not args.partial:
        assert len(steps) == len(manifest["cases"])
    assert manifest["split_sha256"] == sha256_file(args.split)
    if "prompt_sha256" in manifest:
        assert sha256_file(root / "solve-prompt.md") == manifest["prompt_sha256"]
        assert sha256_file(root / "reflection-prompt.md") == manifest["reflection_prompt_sha256"]
        assert sha256_file(root / "config.toml") == manifest["config_sha256"]
        assert sha256_file(root / "feedback.toml") == manifest["feedback_config_sha256"]
    policy = None
    if "publication_policy" in manifest:
        policy = PublicationPolicy.load(root / "publication-policy.toml")
        assert asdict(policy) == manifest["publication_policy"]
        assert sha256_file(root / "publication-policy.toml") == manifest["publication_policy_config_sha256"]
        assert "update_gate" not in manifest and "parent" not in manifest
    if "update_gate" in manifest:
        assert asdict(ReplayConfig.load(root / "update-gate.toml")) == manifest["update_gate"]
        assert sha256_file(root / "update-gate.toml") == manifest["update_gate_config_sha256"]
        assert len(manifest["replay_serving"]) == len(manifest["replay_endpoints"]) > 0
        for evidence, endpoint in zip(manifest["replay_serving"], manifest["replay_endpoints"]):
            validate_serving(evidence, solve_config, endpoint)
    parent = manifest.get("parent")
    inherited = parent["training_cases"] if parent else 0
    if parent:
        assert sha256_file(root / "parent-manifest.json") == parent["manifest_sha256"]
        assert sha256_file(root / "parent-audit.json") == parent["audit_sha256"]
        assert read(root / "parent-manifest.json") == parent["manifest"]
        parent_audit = read(root / "parent-audit.json")
        assert parent_audit["verified_training_cases"] == inherited
        for relative, digest in parent_audit["artifact_sha256"].items():
            assert sha256_file(root / relative) == digest, relative
        verify_sources(parent["manifest"])
    repository = ObservationRepository(archive)
    sessions, results, hashes = set(), [], {}
    replay_sessions = 0
    version = 0
    for position, (step, case) in enumerate(zip(steps, manifest["cases"])):
        directory = root / "steps" / f"{position:04d}"
        assert step == read(directory / "step.json") and step["position"] == position
        assert step["version_before"] == version
        if position < inherited:
            version = step["version_after"]
            result = read(directory / "solve/prediction.json")
            assert result["expected_label"] == case["pathology"] and result["admission_id"] == case["admission_id"]
            results.append(result)
            for phase in ("solve", "reflection"):
                session = read(directory / phase / "result.json")["session_id"]
                assert session not in sessions
                sessions.add(session)
            assert verify_snapshot(root / f"skills/v{version}")["tree_sha256"] == step["tree_sha256"]
            continue
        before = verify_snapshot(root / f"skills/v{version}")
        solve, reflection = directory / "solve", directory / "reflection"
        result = read(solve / "prediction.json")
        raw = read(solve / "result.json")
        assert all(result[k] == v for k, v in raw.items())
        assert result["expected_label"] == case["pathology"]
        assert result["admission_id"] == case["admission_id"]
        assert read(solve / "observations.json") == repository.get(case["admission_id"]).to_dict()
        assert verify_snapshot(solve / "skills-before") == verify_snapshot(solve / "skills-after") == before
        assert result["skill_hash_before"] == result["skill_hash_after"] == before["tree_sha256"]
        assert (solve / "trajectory.json").read_text() == trajectory(solve)
        score = score_response(result["final_response"], case["pathology"])
        if result["status"] != "completed":
            score["correct"] = False
        assert result["score"] == score and step["correct"] == score["correct"]
        results.append(result)
        skipped = step.get("reflection_status") == "skipped"
        phases = [(solve, ALLOWED_TOOLS, manifest["settings"], "solve-prompt.md")]
        if skipped:
            assert manifest.get("personalized_protocol") == "native-teacher-advice-v1"
            assert manifest.get("teacher_failure_policy") == "max-tokens-reject-update-continue-v1"
            assert not reflection.exists()
            assert step["teacher_status"] == "incomplete"
            assert step["teacher_finish_reason"] == "max-tokens"
            assert step["update_status"] == "rejected" and step["rejection_reason"]
            assert step["version_after"] == version and step["tree_sha256"] == before["tree_sha256"]
        else:
            context = read(reflection / "context.json")
            assert context.get("feedback_mode", "score-gold-trajectory") == manifest["feedback"]
            validate_context_paths(context, recorded_root, position, version)
            native = context.get("skill_interface") == "native-v1"
            assert native == (manifest.get("skill_update_protocol") ==
                              "native-v1-count12-no-byte-cap-optional-rationale")
            phases.append((reflection, reflection_tools(context), manifest["reflection_settings"], "reflection-prompt.md"))
        if manifest.get("personalized_protocol") == "native-teacher-advice-v1":
            teacher = directory / "teacher"
            teacher_context = read(teacher / "context.json")
            assert [Path(p) for p in teacher_context["cases"]] == [
                recorded_root / "steps" / f"{i:04d}/solve" for i in range(position + 1)]
            assert teacher_context["library_hash"] == before["tree_sha256"]
            assert step["teacher_library_hash"] == before["tree_sha256"]
            teacher_result = read(teacher / "result.json")
            assert teacher_result["skill_hash_before"] == teacher_result["skill_hash_after"] == before["tree_sha256"]
            if skipped:
                assert teacher_result["status"] == "incomplete"
                assert teacher_result["finish_reason"] == "max-tokens" and not teacher_result.get("error")
                teacher_events = [json.loads(line) for line in (teacher / "events.jsonl").read_text().splitlines()]
                endings = [e for e in teacher_events if e["type"] == "turn/end"]
                assert endings[-1]["data"]["reason"]["kind"] == "max-tokens"
            else:
                assert step["reflection_library_hash"] == before["tree_sha256"]
                assert teacher_result["status"] == "completed"
            for frozen in ("source-skills", "skills-before", "skills-after"):
                assert verify_snapshot(teacher / frozen) == before
            if not skipped:
                advice = read(teacher / "advice.json")
                assert read(reflection / "teacher-advice.json") == advice
            assert sha256_file(root / "teacher.toml") == manifest["teacher_config_sha256"]
            assert sha256_file(root / "teacher-prompt.md") == manifest["teacher_prompt_sha256"]
            # Validate relocated evidence without altering saved absolute references.
            relocated = dict(teacher_context, cases=[str(root / "steps" / f"{i:04d}/solve") for i in range(position + 1)])
            if not skipped:
                validate_advice(teacher, relocated, advice)
            teacher_config = saved_config("teacher.toml", "teacher-prompt.md", manifest["teacher_settings"])
            assert teacher_config.model_revision == manifest["teacher_model_revision"]
            validate_serving(manifest["teacher_serving"], teacher_config, manifest["teacher_endpoint"])
            phases.append((teacher, TEACHER_TOOLS, manifest["teacher_settings"], "teacher-prompt.md"))
        for phase, allowed, settings, prompt_name in phases:
            raw = read(phase / "result.json")
            assert raw["session_id"] not in sessions
            sessions.add(raw["session_id"])
            prompt = render_prompt((root / prompt_name).read_text(), HarnessSettings(**settings))
            assert (phase / "prompt.md").read_text() == prompt
            patch = read(phase / "patch.yml")
            if manifest.get("schema_version", 1) >= 2:
                endpoint = manifest["endpoint"] if phase == solve else manifest["reflection_endpoint"]
                if phase.name == "teacher":
                    endpoint = manifest["teacher_endpoint"]
                validate_phase_connection(patch, raw, settings, endpoint)
            assert next(p["config"]["personaPrefix"] for p in patch if p.get("id") == "system-prompt") == prompt
            events = [json.loads(line) for line in (phase / "events.jsonl").read_text().splitlines()]
            if manifest.get("personalized_protocol") and phase == reflection:
                user_text = "\n".join(b.get("text", "") for event in events if event["type"] == "user/message"
                                      for b in event["data"].get("message", event["data"])["content"])
                assert (reflection / "input.md").read_text() in user_text
                assert json.dumps(advice, indent=2) in user_text
            if verify_unstarted_session(raw, events):
                # No request header or tool catalog exists before initialization.
                assert not (phase / "tools.json").exists()
                if phase == reflection:
                    assert step['reflection_status'] == 'error'
                    assert step['update_status'] == 'rejected'
                    assert step['version_before'] == step['version_after']
                continue
            if manifest.get("schema_version", 1) >= 2:
                headers = [e["data"]["header"]["config"] for e in events if e["type"] == "request/header"]
                assert headers
                for header in headers:
                    assert header["provider"] == "local-qwen" and header["model"] == settings["model"]
                    assert header["maxTokens"] == settings["max_tokens"]
                    assert header.get("reasoningEffort") == settings["reasoning_effort"]
            catalogs = [e["data"]["header"]["tools"] for e in events if e["type"] == "request/header" and "tools" in e["data"]["header"]]
            assert catalogs and all({t["name"] for t in tools} == allowed for tools in catalogs)
            assert read(phase / "tools.json") == catalogs[-1]
            if raw["status"] == "completed":
                last = [e["data"]["message"] for e in events if e["type"] == "assistant/message"][-1]
                assert "".join(b["text"] for b in last["content"] if b["type"] == "text") == raw["final_response"]
        if "replay_gate" in step:
            assert "update_gate" in manifest
            replay_sessions += audit_gate(root, manifest, step, repository, seen_sessions=sessions)
        elif "update_gate" in manifest:
            assert step["update_status"] == "rejected", "Published without a replay decision"
        assert "publication_policy" not in step or policy is not None
        if step["update_status"] in {"accepted", "unchanged", "blocked"} or "replay_gate" in step:
            assert read(reflection / "result.json")["status"] == "completed"
            selected = read(reflection / "selected.json")
            attempt = reflection / "attempts" / selected["validation_id"]
            assert read(attempt / "validation.json")["status"] == "passed"
            proposal = read(attempt / "proposal.json")
            audit_reflection_reads(reflection, root / f"skills/v{version}/skills", proposal,
                                   position, len(trajectory(solve)), native=native)
            proposed = verify_snapshot(attempt / "snapshot")
            if not native:
                assert sum(p.stat().st_size for p in (attempt / "snapshot/skills").glob("*/SKILL.md")) <= 32000
            assert selected["tree_sha256"] == proposed["tree_sha256"]
            with tempfile.TemporaryDirectory() as temporary:
                temp = Path(temporary)
                apply_proposal(root / f"skills/v{version}/skills", temp / "candidate", read(attempt / "proposal.json"))
                assert snapshot(temp / "candidate", temp / "snapshot") == proposed
            if policy:
                audit_publication(policy, step, result["status"], score["correct"], proposed != before)
            else:
                assert step["update_status"] != "blocked"
            if step["update_status"] in {"accepted", "unchanged"}:
                version += proposed != before
                assert verify_snapshot(root / f"skills/v{version}") == proposed
            elif step["update_status"] == "rejected":
                assert not step["replay_gate"]["accepted"] and step["rejection_reason"]
        else:
            assert "publication_policy" not in step
            assert step["update_status"] == "rejected" and step["rejection_reason"]
        assert step["version_after"] == version
        assert step["tree_sha256"] == verify_snapshot(root / f"skills/v{version}")["tree_sha256"]
        for path in directory.rglob("*"):
            if path.is_file() and "home" not in path.parts and "workspace" not in path.parts:
                hashes[str(path.relative_to(root))] = sha256_file(path)
    if parent:
        hashes.update(read(root / "parent-audit.json")["artifact_sha256"])
    stored = read(root / "summary.json")
    assert all(stored[k] == v for k, v in summarize(results).items())
    if policy:
        assert stored["publication_policy"] == asdict(policy)
        assert stored["policy_blocked_updates"] == sum(s["update_status"] == "blocked" for s in steps)
    plan = read(root / "checkpoints.json")
    assert plan == checkpoint_plan(steps, verify_snapshot(root / "skills/v0")["tree_sha256"], [p["training_cases"] for p in plan])
    report = {"verified_training_cases": len(steps), "planned_training_cases": len(manifest["cases"]),
              "training_complete": len(steps) == len(manifest["cases"]), "unique_agent_sessions": len(sessions),
              "skill_versions": version, "accepted_updates": stored["accepted_updates"],
              "rejected_updates": stored["rejected_updates"], "manifest_sha256": sha256_file(root / "manifest.json"),
              "artifact_sha256": hashes}
    if policy:
        report["policy_blocked_updates"] = stored["policy_blocked_updates"]
    if "update_gate" in manifest:
        report["verified_replay_sessions"] = replay_sessions
    if args.recorded_root:
        report["recorded_root"] = str(recorded_root)
    (root / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    checkpoint = root / "checkpoints" / f"after-{len(steps):04d}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "audit.json", "checkpoints.json"):
        (checkpoint / name).write_bytes((root / name).read_bytes())
    print(json.dumps({k: v for k, v in report.items() if k != "artifact_sha256"}, indent=2))


if __name__ == "__main__":
    main()
