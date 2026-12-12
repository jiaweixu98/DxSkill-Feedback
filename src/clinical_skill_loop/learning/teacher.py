"""Read-only native-Harness personalized advice with audited evidence access."""
import argparse
import json
import sys
from pathlib import Path

from ..agent.harness import run_session
from ..agent.patch import baseline_patch
from ..agent.skills import verify_snapshot
from .feedback import FeedbackReader, evidence_was_read, loaded_native_skills
from .library import library_stats

FIELDS = {"experience_pattern", "test_ordering_experience",
          "diagnostic_decision_experience", "recommended_library_action"}
TOOLS = {"skill", "mcp__teacher__read_case", "mcp__teacher__submit_advice"}


def validate_advice(root: Path, context: dict, advice: dict) -> None:
    if not isinstance(advice, dict) or set(advice) != FIELDS:
        raise ValueError("Advice requires exactly the four documented fields")
    if any(not isinstance(v, str) or not v.strip() for v in advice.values()):
        raise ValueError("Advice fields must be nonempty strings")
    source = verify_snapshot(root / "source-skills")
    if source["tree_sha256"] != context["library_hash"]:
        raise ValueError("Teacher source snapshot differs from frozen version")
    position = len(context["cases"]) - 1
    length = len((Path(context["cases"][-1]) / "trajectory.json").read_text(encoding="utf-8"))
    if not evidence_was_read(root / "access.jsonl", position, length, require_library=False):
        raise ValueError("Read every page of the current trajectory before submitting advice")
    action, separator, reason = advice["recommended_library_action"].partition(" - ")
    if not separator or not reason.strip():
        raise ValueError("recommended_library_action must be ACTION - reason")
    existing = {p.parent.name for p in (root / "source-skills/skills").glob("*/SKILL.md")}
    loaded = loaded_native_skills(root / "events.jsonl")
    if action != "NONE":
        kind, colon, name = action.partition(":")
        if not colon or kind not in {"REFINE", "CREATE", "DELETE"} or not name:
            raise ValueError("Use NONE, REFINE:name, CREATE:name, or DELETE:name")
        if kind in {"REFINE", "DELETE"} and (name not in existing or name not in loaded):
            raise ValueError("Load the existing target skill successfully before recommending changes")
        if kind == "CREATE" and name in existing:
            raise ValueError("Use REFINE for an existing skill")
    # Any explicitly named existing skill in advice must have been read, including
    # targets mentioned in prose instead of the structured action field.
    mentioned = {name for name in existing if any(name in value for value in advice.values())}
    if mentioned - loaded:
        raise ValueError("Load skills mentioned in advice first: " + ", ".join(sorted(mentioned - loaded)))


def teacher_patch(root, endpoint, settings, prompt):
    patch = baseline_patch(root, endpoint, settings, prompt)
    plugins = patch[-1]["insert"]
    plugins[:] = [p for p in plugins if p["id"] != "clinical-mcp"]
    plugins.append({"id": "teacher-mcp", "name": "@deepseek-ai/dsh-mcp-client", "config": {
        "serverName": "teacher", "transport": "stdio", "command": sys.executable,
        "args": ["-m", "clinical_skill_loop.learning.teacher", str(root / "context.json")],
        "failOnStartupError": True}})
    return patch


def read_advice(root, library_hash):
    """Recover a completed session; token exhaustion skips this update, never retries."""
    result = json.loads((root / "result.json").read_text())
    if result["skill_hash_before"] != library_hash or result["skill_hash_after"] != library_hash:
        raise ValueError("Teacher frozen library hash mismatch")
    if result["status"] == "incomplete" and result.get("finish_reason") == "max-tokens" and not result.get("error"):
        return None
    if result["status"] != "completed":
        raise ValueError("Teacher session failed: " + str(result.get("error", result.get("finish_reason"))))
    advice = json.loads((root / "advice.json").read_text())
    validate_advice(root, json.loads((root / "context.json").read_text()), advice)
    return advice


def advise(root, endpoint, config, cases, library, library_hash):
    root.mkdir(parents=True, exist_ok=False)
    context = {"cases": [str(p.resolve()) for p in cases], "library_hash": library_hash}
    (root / "context.json").write_text(json.dumps(context, indent=2))
    stats = library_stats(library)
    message = (f"Advise on completed training case at position {len(cases)-1}. "
               "Read its full trajectory and dataset gold diagnosis through read_case, following next_offset to null. "
               "Use the native skill catalog and skill(name). Read existing skills before recommending changes. "
               f"Current library: {stats['skill_count']} skills; {stats['remaining_slots']} remaining slots; "
               "maximum 12 skills, no total-byte cap. Submit advice with submit_advice. "
               "You cannot edit or publish skills.")
    (root / "input.md").write_text(message, encoding="utf-8")
    result = run_session(root, endpoint, config.agent, config.prompt_template, message,
                         skill_source=library, patch_factory=teacher_patch, allowed_tools=TOOLS)
    return read_advice(root, library_hash)


def main():
    from mcp.server.fastmcp import FastMCP
    parser = argparse.ArgumentParser()
    parser.add_argument("context", type=Path)
    args = parser.parse_args()
    root = args.context.parent
    context = json.loads(args.context.read_text())
    reader = FeedbackReader(context, root / "access.jsonl")
    mcp = FastMCP("teacher")

    @mcp.tool()
    def read_case(position: int, offset: int) -> dict:
        """Read current completed case, dataset gold and trajectory. Follow next_offset until null."""
        if position != len(context["cases"]) - 1:
            raise ValueError("Only the current completed case is available to the teacher")
        return reader.read_case(position, offset)

    @mcp.tool()
    def submit_advice(advice: dict) -> dict:
        """Submit four strings: experience_pattern, test_ordering_experience,
        diagnostic_decision_experience, recommended_library_action (ACTION - reason).
        Actions: NONE, REFINE:name, CREATE:name, DELETE:name. Read evidence first.
        This records advice only and never modifies the library.
        """
        try:
            if (root / "advice.json").exists():
                raise ValueError("Advice already submitted")
            validate_advice(root, context, advice)
            (root / "advice.json").write_text(json.dumps(advice, indent=2), encoding="utf-8")
            response = {"status": "submitted"}
        except ValueError as exc:
            response = {"status": "rejected", "reason": str(exc)}
        with (root / "submissions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"advice": advice, "result": response}) + "\n")
        return response

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
