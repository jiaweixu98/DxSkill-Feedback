"""Sequential training: solve, score, reflect, validate, publish, then next case."""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from ..agent.harness import run_case
from ..agent.skills import snapshot, verify_snapshot
from ..agent.tools import ObservationRepository
from ..data.archive import CDMArchive, sha256_file
from ..data.validation import validate_split
from ..evaluation.diagnosis import score_response, summarize
from ..learning.feedback import FEEDBACK_MODES, evidence_was_read, trajectory
from ..learning.library import publish, library_stats
from ..learning.reflection import reflect
from ..learning.report import write_index, write_diff, write_training_summary
from ..learning.state import parent_state, inherit, committed_steps, preserve_incomplete
from ..learning.replay import ReplayConfig, run_gate
from ..learning.publication import PublicationPolicy, publish_candidate
from .config import load_config
from .serving import validate_serving, check_serving_resume


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint_plan(steps: list[dict], initial_hash: str, cutoffs: list[int]) -> list[dict]:
    """Evaluate each distinct nonempty library once; reuse the existing baseline."""
    seen = {initial_hash: "existing-empty-skill-baseline"}
    checkpoints = []
    for cutoff in cutoffs:
        record = {"training_cases": cutoff, "version": 0, "tree_sha256": initial_hash} if cutoff == 0 else {
            "training_cases": cutoff, "version": steps[cutoff - 1]["version_after"],
            "tree_sha256": steps[cutoff - 1]["tree_sha256"]}
        digest = record["tree_sha256"]
        if digest in seen:
            record["reuse"] = seen[digest]
        else:
            record["evaluate"] = True
            seen[digest] = f"after-{cutoff:03d}"
        checkpoints.append(record)
    return checkpoints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--split", type=Path, default=Path("data/splits/pilot-seed42.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/learning.toml"))
    parser.add_argument("--feedback-config", type=Path, default=Path("configs/feedback.toml"))
    parser.add_argument("--feedback-mode", choices=FEEDBACK_MODES, default="score-gold-trajectory")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--serving-manifest", type=Path, required=True)
    parser.add_argument("--reflection-endpoint", help="Independent skill-update endpoint; defaults to the solver")
    parser.add_argument("--reflection-serving-manifest", type=Path)
    parser.add_argument("--teacher-config", type=Path)
    parser.add_argument("--teacher-endpoint")
    parser.add_argument("--teacher-serving-manifest", type=Path)
    parser.add_argument("--publication-policy-config", type=Path, help="Optional deterministic publication policy TOML")
    parser.add_argument("--update-gate-config", type=Path, help="Optional training-only replay gate TOML")
    parser.add_argument("--replay-endpoint", action="append", default=[], help="Dedicated replay endpoint; repeat for parallel workers")
    parser.add_argument("--replay-serving-manifest", type=Path, action="append", default=[])
    parser.add_argument("--limit", type=int, help="Pilot only; omit for all training cases")
    parser.add_argument("--continue-from", type=Path, help="Audited parent run whose prefix and final skills are retained")
    parser.add_argument("--stop-after", type=int, help="Pause after this cumulative case count without changing the planned split")
    parser.add_argument("--resume", action="store_true", help="Recover this run using its committed step records")
    parser.add_argument("--stop-file", type=Path, help="Finish the current case and pause when this file exists")
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[0, 10, 25, 50, 100, 250, 500, 750, 1000])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after <= 0:
        parser.error("--stop-after must be positive")
    solve, feedback = load_config(args.config), load_config(args.feedback_config)
    teacher_flags = (args.teacher_config, args.teacher_endpoint, args.teacher_serving_manifest)
    if any(teacher_flags) and not all(teacher_flags):
        parser.error("Pair --teacher-config, --teacher-endpoint and --teacher-serving-manifest")
    teacher = load_config(args.teacher_config) if args.teacher_config else None
    teacher_serving = json.loads(args.teacher_serving_manifest.read_text()) if teacher else None
    if teacher:
        if args.continue_from or args.feedback_mode != "score-gold-trajectory" or args.update_gate_config or args.publication_policy_config:
            parser.error("Personalized native protocol starts empty and requires gold feedback without extra publication gates")
        if (solve.agent.model, solve.model_revision) != (feedback.agent.model, feedback.model_revision):
            parser.error("Student diagnosis and reflection must use the same weights")
        if any(c.agent.max_tokens > 8192 for c in (solve, feedback, teacher)):
            parser.error("Personalized protocol caps per-response output at 8192")
        validate_serving(teacher_serving, teacher, args.teacher_endpoint)
    different_model = (solve.agent.model, solve.model_revision) != (feedback.agent.model, feedback.model_revision)
    if different_model and (not args.reflection_endpoint or not args.reflection_serving_manifest):
        parser.error("A different reflection model requires its own endpoint and serving manifest")
    reflection_endpoint = args.reflection_endpoint or args.endpoint
    publication_policy = PublicationPolicy.load(args.publication_policy_config) if args.publication_policy_config else None
    if publication_policy and (args.update_gate_config or args.continue_from):
        parser.error("Publication-policy experiments start empty and do not combine with replay; continue with --resume")
    gate_config = ReplayConfig.load(args.update_gate_config) if args.update_gate_config else None
    if bool(gate_config) != bool(args.replay_endpoint) or len(args.replay_endpoint) != len(args.replay_serving_manifest):
        parser.error("A replay gate requires paired --replay-endpoint and --replay-serving-manifest arguments")
    if gate_config and args.continue_from:
        parser.error("Start a replay setting from empty skills; use --resume to continue the same run")
    if len(set(args.replay_endpoint)) != len(args.replay_endpoint) or any(
            endpoint in (args.endpoint, reflection_endpoint) for endpoint in args.replay_endpoint):
        parser.error("Replay endpoints must be distinct and separate from learning endpoints")
    replay_serving = [json.loads(path.read_text()) for path in args.replay_serving_manifest]
    serving = json.loads(args.serving_manifest.read_text())
    reflection_serving = json.loads(args.reflection_serving_manifest.read_text()) if args.reflection_serving_manifest else serving
    validate_serving(serving, solve, args.endpoint)
    validate_serving(reflection_serving, feedback, reflection_endpoint)
    for evidence, endpoint in zip(replay_serving, args.replay_endpoint):
        validate_serving(evidence, solve, endpoint)
    split = json.loads(args.split.read_text())
    archive = CDMArchive(args.archive)
    validate_split(archive, split)
    cases = split["train"]
    if args.limit is not None:
        if not 1 <= args.limit <= len(cases):
            parser.error("Invalid training limit")
        cases = cases[:args.limit]
    root = args.output.resolve()
    exists = (root / "manifest.json").exists()
    if exists != args.resume:
        parser.error("Use --resume for an existing run, or a new directory for a new run")
    parent = parent_state(args.continue_from, cases, asdict(solve.agent), solve.model_revision, solve.prompt_template) if args.continue_from else None
    root.mkdir(parents=True, exist_ok=True)
    if parent and "publication_policy" in parent["manifest"]:
        parser.error("Continue publication-policy experiments using --resume")
    if parent and parent["manifest"]["archive_sha256"] != split["archive_sha256"]:
        raise ValueError("Continuation archive differs from its parent")
    source = Path(__file__).resolve().parents[1]
    manifest = {"schema_version": 2, "experiment": "sequential-skill-learning", "partition": "train",
                "cases": cases, "feedback": args.feedback_mode, "history": "all-completed-training-cases",
                "settings": asdict(solve.agent), "reflection_settings": asdict(feedback.agent),
                "model_revision": solve.model_revision, "endpoint": args.endpoint,
                "reflection_model_revision": feedback.model_revision, "reflection_endpoint": reflection_endpoint,
                "reflection_serving": reflection_serving,
                "prompt_sha256": hashlib.sha256(solve.prompt_template.encode()).hexdigest(),
                "reflection_prompt_sha256": hashlib.sha256(feedback.prompt_template.encode()).hexdigest(),
                "skill_update_protocol": "native-v1-count12-no-byte-cap-optional-rationale",
                "config_sha256": sha256_file(args.config), "feedback_config_sha256": sha256_file(args.feedback_config),
                "packages": {p: importlib.metadata.version(p)
                             for p in ["deepseek-harness-sdk", "deepseek-harness-runtime-bin", "mcp"]},
                "archive_sha256": split["archive_sha256"], "split_sha256": sha256_file(args.split),
                "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "source_sha256": {str(p.relative_to(source)): sha256_file(p) for p in sorted(source.rglob("*"))
                                  if p.is_file() and "__pycache__" not in p.parts},
                "serving": serving,
                "metric": "single-final-JSON-primary-diagnosis-v2", "started_unix": time.time()}
    if teacher:
        manifest.update(teacher_settings=asdict(teacher.agent), teacher_model_revision=teacher.model_revision,
                        teacher_serving=teacher_serving, teacher_endpoint=args.teacher_endpoint,
                        teacher_config_sha256=sha256_file(args.teacher_config),
                        teacher_prompt_sha256=hashlib.sha256(teacher.prompt_template.encode()).hexdigest(),
                        personalized_protocol="native-teacher-advice-v1", reflection_interval=1,
                        teacher_failure_policy="max-tokens-reject-update-continue-v1")
    if publication_policy:
        manifest.update(publication_policy=asdict(publication_policy),
                        publication_policy_config_sha256=sha256_file(args.publication_policy_config))
    if gate_config:
        manifest.update(update_gate=asdict(gate_config), replay_endpoints=args.replay_endpoint,
                        replay_serving=replay_serving, update_gate_config_sha256=sha256_file(args.update_gate_config))
    if parent:
        manifest["parent"] = parent
        manifest["reflection_transition"] = {"starts_at_case": parent["training_cases"] + 1,
            "previous_settings": parent["manifest"]["reflection_settings"], "current_settings": asdict(feedback.agent)}
    if args.resume:
        saved = json.loads((root / "manifest.json").read_text())
        ignored = {"started_unix", "source_commit", "serving", "reflection_serving", "replay_serving", "teacher_serving"}
        if {k: v for k, v in saved.items() if k not in ignored} != {k: v for k, v in manifest.items() if k not in ignored}:
            raise ValueError("Resume source, data, prompt, or configuration differs from the saved run")
        check_serving_resume(saved["serving"], manifest["serving"])
        check_serving_resume(saved["reflection_serving"], manifest["reflection_serving"])
        if teacher:
            check_serving_resume(saved["teacher_serving"], manifest["teacher_serving"])
        for previous, current in zip(saved.get("replay_serving", []), replay_serving):
            check_serving_resume(previous, current)
        restarts = root / "restarts"
        restarts.mkdir(exist_ok=True)
        write_json(restarts / f"{time.time_ns()}.json", {"time_unix": time.time(), "serving": manifest["serving"],
                                                       "reflection_serving": manifest["reflection_serving"],
                                                       "replay_serving": replay_serving,
                                                       "teacher_serving": teacher_serving})
        manifest = saved
    else:
        if parent:
            inherit(args.continue_from.resolve(), root)
        write_json(root / "manifest.json", manifest)
    (root / "solve-prompt.md").write_text(solve.prompt_template)
    (root / "reflection-prompt.md").write_text(feedback.prompt_template)
    (root / "config.toml").write_bytes(args.config.read_bytes())
    (root / "feedback.toml").write_bytes(args.feedback_config.read_bytes())
    if teacher:
        (root / "teacher.toml").write_bytes(args.teacher_config.read_bytes())
        (root / "teacher-prompt.md").write_text(teacher.prompt_template, encoding="utf-8")
    if publication_policy:
        (root / "publication-policy.toml").write_bytes(args.publication_policy_config.read_bytes())
    if gate_config:
        (root / "update-gate.toml").write_bytes(args.update_gate_config.read_bytes())
    versions = root / "skills"
    if not (versions / "v0").exists():
        empty = root / "empty-skills"
        empty.mkdir(exist_ok=True)
        snapshot(empty, versions / "v0")
    initial = verify_snapshot(versions / "v0")
    steps = committed_steps(root)
    if len(steps) > len(cases):
        raise ValueError("Saved progress exceeds the requested training partition")
    version = steps[-1]["version_after"] if steps else 0
    completed = [root / "steps" / f"{i:04d}/solve" for i in range(len(steps))]
    predictions = [json.loads((directory / "prediction.json").read_text()) for directory in completed]
    repository = ObservationRepository(archive)
    started = time.monotonic()
    inherited_count = parent["training_cases"] if parent else 0
    stop_at = min(args.stop_after or len(cases), len(cases))
    if stop_at < len(steps):
        parser.error("--stop-after precedes already committed progress")
    for position in range(len(steps), stop_at):
        if args.stop_file and args.stop_file.exists():
            print(json.dumps({"paused": "stop-file", "committed_cases": len(steps)}), flush=True)
            break
        case = cases[position]
        step_start = time.monotonic()
        step_root = root / "steps" / f"{position:04d}"
        library = versions / f"v{version}" / "skills"
        directory = step_root / "solve"
        if (directory / "result.json").exists():
            result = json.loads((directory / "result.json").read_text())
            if result["skill_hash_before"] != verify_snapshot(versions / f"v{version}")["tree_sha256"]:
                raise ValueError("Recovered solve used a different skill version")
        else:
            preserve_incomplete(directory)
            result = run_case(repository.get(case["admission_id"]), directory, args.endpoint,
                              solve.agent, solve.prompt_template, skill_source=library)
        result.update(position=position, admission_id=case["admission_id"], expected_label=case["pathology"])
        result["score"] = score_response(result["final_response"], case["pathology"])
        if result["status"] != "completed":
            result["score"]["correct"] = False
        write_json(directory / "prediction.json", result)
        text = trajectory(directory)
        (directory / "trajectory.json").write_text(text, encoding="utf-8")
        completed.append(directory)
        predictions.append(result)
        record = {"position": position, "training_cases": position + 1, "version_before": version,
                  "correct": result["score"]["correct"], "solve_status": result["status"]}
        reflection_root = step_root / "reflection"
        teacher_advice = None
        frozen_hash = verify_snapshot(versions / f"v{version}")["tree_sha256"]
        if teacher:
            from ..learning.teacher import advise, read_advice
            teacher_root = step_root / "teacher"
            if (teacher_root / "result.json").exists():
                teacher_advice = read_advice(teacher_root, frozen_hash)
            else:
                preserve_incomplete(teacher_root)
                teacher_advice = advise(teacher_root, args.teacher_endpoint, teacher, completed, library, frozen_hash)
            record.update(teacher_status="completed" if teacher_advice is not None else "incomplete",
                          teacher_library_hash=frozen_hash)
        teacher_exhausted = teacher is not None and teacher_advice is None
        if teacher_exhausted:
            record["teacher_finish_reason"] = "max-tokens"
            if reflection_root.exists():
                raise ValueError("Unexpected reflection artifacts after failed teacher session")
            reflection = {"status": "skipped", "elapsed_seconds": 0}
        elif (reflection_root / "result.json").exists():
            reflection = json.loads((reflection_root / "result.json").read_text())
        else:
            preserve_incomplete(reflection_root)
            mode_options = ({"feedback_mode": args.feedback_mode}
                            if args.feedback_mode != "score-gold-trajectory" else {})
            if teacher:
                mode_options["teacher_advice"] = teacher_advice
            reflection = reflect(reflection_root, reflection_endpoint, feedback.agent,
                                 feedback.prompt_template, completed, library, **mode_options)
        record["reflection_status"] = reflection["status"]
        if teacher and not teacher_exhausted:
            if reflection.get("skill_hash_before") != frozen_hash or reflection.get("skill_hash_after") != frozen_hash:
                raise ValueError("Teacher/student frozen library mismatch; stop before publication")
            if json.loads((reflection_root / "teacher-advice.json").read_text()) != teacher_advice:
                raise ValueError("Student did not receive the recorded teacher advice")
            record["reflection_library_hash"] = frozen_hash
        try:
            if teacher_exhausted:
                raise ValueError("Teacher output budget exhausted (max-tokens); reflection skipped")
            if reflection["status"] != "completed":
                raise ValueError("Reflection did not complete")
            context_path = reflection_root / "context.json"
            context = json.loads(context_path.read_text()) if context_path.exists() else {}
            native = context.get("skill_interface") == "native-v1"
            if not evidence_was_read(step_root / "reflection/access.jsonl", position, len(text),
                                     require_library=not native):
                raise ValueError("Reflection did not read the complete current trajectory"
                                 + ("" if native else " and library"))
            selected_path = step_root / "reflection/selected.json"
            if not selected_path.exists():
                raise ValueError("No validated proposal submitted through submit_skills")
            selected = json.loads(selected_path.read_text())
            attempt = step_root / "reflection/attempts" / selected["validation_id"]
            skill_manifest = verify_snapshot(attempt / "snapshot")
            if skill_manifest["tree_sha256"] != selected["tree_sha256"]:
                raise ValueError("Submitted skill snapshot changed")
            proposal = json.loads((attempt / "proposal.json").read_text())
            if native:
                from ..learning.workshop import SkillWorkshop
                SkillWorkshop(context, reflection_root).check_loaded_skills(proposal)
            record["rationale_provided"] = "rationale" in proposal
            write_json(step_root / "proposal.json", proposal)
            record["validation_id"] = selected["validation_id"]
            record["validation_attempts"] = len(list((step_root / "reflection/attempts").iterdir()))
            if gate_config:
                gate = run_gate(step_root / "replay", config=gate_config, position=position,
                                training_cases=cases, parent=versions / f"v{version}",
                                candidate=attempt / "snapshot", repository=repository,
                                settings=solve.agent, prompt=solve.prompt_template, endpoints=args.replay_endpoint)
                record["replay_gate"] = {key: gate[key] for key in
                                         ("accepted", "skipped", "correct", "attempts_per_library",
                                          "cumulative_session_seconds", "usage")}
                if not gate["accepted"]:
                    raise ValueError("Training replay gate: candidate correct count below parent")
            if publication_policy:
                version, skill_manifest, status, decision = publish_candidate(
                    attempt / "snapshot", versions, version, publication_policy,
                    solve_status=result["status"], correct=result["score"]["correct"])
                record.update(update_status=status, publication_policy=decision)
            else:
                version, skill_manifest = publish(attempt / "snapshot/skills", versions, version)
                record["update_status"] = "accepted" if version != record["version_before"] else "unchanged"
        except (ValueError, TypeError) as exc:
            record.update(update_status="rejected", rejection_reason=str(exc))
            skill_manifest = json.loads((versions / f"v{version}/manifest.json").read_text())
        record.update(version_after=version, tree_sha256=skill_manifest["tree_sha256"],
                      elapsed_seconds=round(max(time.monotonic() - step_start, result["elapsed_seconds"] + reflection["elapsed_seconds"]), 3))
        record["library_stats"] = library_stats(versions / f"v{version}/skills")
        write_diff(library, versions / f"v{version}/skills", step_root / "skills.diff")
        steps.append(record)
        write_json(step_root / "step.json", record)
        write_json(root / "steps.json", steps)
        cutoffs = sorted({n for n in args.checkpoints if 0 <= n <= len(steps)} | {0, len(steps)})
        write_json(root / "checkpoints.json", checkpoint_plan(steps, initial["tree_sha256"], cutoffs))
        write_index(root, steps)
        print(json.dumps(record), flush=True)
    completed_count = len(steps)
    cutoffs = sorted({n for n in args.checkpoints if 0 <= n <= completed_count} | {0, completed_count})
    write_json(root / "checkpoints.json", checkpoint_plan(steps, initial["tree_sha256"], cutoffs))
    summary = summarize(predictions)
    summary.update(training_cases=completed_count, planned_training_cases=len(cases),
                   training_complete=completed_count == len(cases), skill_versions=version,
                   accepted_updates=sum(s["update_status"] == "accepted" for s in steps),
                   unchanged_updates=sum(s["update_status"] == "unchanged" for s in steps),
                   rejected_updates=sum(s["update_status"] == "rejected" for s in steps),
                   elapsed_seconds=round(sum(s["elapsed_seconds"] for s in steps), 3),
                   inherited_training_cases=inherited_count, new_training_cases=completed_count - inherited_count,
                   new_phase_rejected_updates=sum(s["update_status"] == "rejected" for s in steps[inherited_count:]),
                   session_elapsed_seconds=round(time.monotonic() - started, 3), finished_unix=time.time())
    if publication_policy:
        summary["policy_blocked_updates"] = sum(s["update_status"] == "blocked" for s in steps)
        summary["publication_policy"] = asdict(publication_policy)
    if gate_config:
        gates = [step["replay_gate"] for step in steps if "replay_gate" in step]
        summary["replay_gate"] = {"decisions": len(gates),
                                  "rejected": sum(not gate["accepted"] for gate in gates),
                                  "skipped": sum(bool(gate["skipped"]) for gate in gates),
                                  "sessions": sum(2 * gate["attempts_per_library"] for gate in gates),
                                  "cumulative_session_seconds": sum(gate["cumulative_session_seconds"] for gate in gates),
                                  "usage": {key: sum(gate["usage"][key] for gate in gates)
                                            for key in ("inputTokens", "outputTokens", "totalTokens")}}
    write_json(root / "summary.json", summary)
    write_training_summary(root, steps, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
