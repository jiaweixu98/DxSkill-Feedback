"""Expose only completed training evidence and the current skill library."""

import argparse
import json
from pathlib import Path

from .guidelines import guideline_for

PAGE_SIZE = 6000
FEEDBACK_MODES = ("score-gold-trajectory", "score-gold-guideline-trajectory",
                  "score-only-trajectory", "trajectory-only")


def visible_prediction(prediction: dict, mode: str) -> dict:
    """Expose only authorized supervision; keep the private scored record intact."""
    if mode not in FEEDBACK_MODES:
        raise ValueError("Unknown feedback mode")
    if mode == "score-gold-trajectory":
        return prediction
    if mode == "score-gold-guideline-trajectory":
        return {**prediction, "clinical_guideline": guideline_for(prediction["expected_label"])}
    # An allowlist also excludes future evaluator fields that might reveal gold.
    visible = {key: prediction[key] for key in ("position", "status", "final_response")
               if key in prediction}
    if mode == "score-only-trajectory":
        visible["score"] = {"correct": prediction["score"]["correct"]}
    return visible


def trajectory(case: Path) -> str:
    """Keep every user/model message and tool outcome; omit duplicate wire frames."""
    records = []
    for line in (case / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        kind, data = event["type"], event["data"]
        if kind in {"user/message", "assistant/message", "tool/result"}:
            message = data.get("message", data)
            records.append({"type": kind, "content": message.get("content", [])})
        elif kind == "tool/call":
            records.append({"type": kind, "name": data["name"], "arguments": data["arguments"]})
    return json.dumps(records, ensure_ascii=False, indent=2)


class FeedbackReader:
    def __init__(self, context: dict, access_log: Path):
        self.context = context
        self.access_log = access_log
        self.mode = context.get("feedback_mode", "score-gold-trajectory")
        if self.mode not in FEEDBACK_MODES:
            raise ValueError("Unknown feedback mode")

    def read_case(self, position: int, offset: int = 0) -> dict:
        cases = self.context["cases"]
        if not 0 <= position < len(cases):
            raise ValueError("Only completed training cases are available")
        directory = Path(cases[position])
        text = (directory / "trajectory.json").read_text(encoding="utf-8")
        if offset < 0 or offset >= max(1, len(text)):
            raise ValueError("Invalid character offset")
        stop = min(offset + PAGE_SIZE, len(text))
        with self.access_log.open("a") as stream:
            stream.write(json.dumps({"position": position, "start": offset, "stop": stop, "length": len(text)}) + "\n")
        return {"prediction": visible_prediction(json.loads((directory / "prediction.json").read_text()), self.mode),
                "trajectory": text[offset:stop], "offset": offset,
                "next_offset": stop if stop < len(text) else None, "total_characters": len(text)}

    def read_library(self) -> dict:
        with self.access_log.open("a") as stream:
            stream.write(json.dumps({"library": True}) + "\n")
        return {str(p.relative_to(self.context["library"])): p.read_text(encoding="utf-8")
                for p in sorted(Path(self.context["library"]).glob("*/SKILL.md"))}

    def list_history(self) -> list[dict]:
        if self.mode == "trajectory-only":
            return [{"position": i} for i in range(len(self.context["cases"]))]
        if self.mode == "score-only-trajectory":
            return [{"position": i, "score": {"correct": record["score"]["correct"]}}
                    for i, directory in enumerate(self.context["cases"])
                    for record in [json.loads((Path(directory) / "prediction.json").read_text())]]
        return [{"position": i, "expected_label": record["expected_label"], "score": record["score"]}
                for i, directory in enumerate(self.context["cases"])
                for record in [json.loads((Path(directory) / "prediction.json").read_text())]]


def evidence_was_read(access_log: Path, position: int, length: int, *, require_library: bool = True) -> bool:
    if not access_log.exists():
        return False
    records = [json.loads(line) for line in access_log.read_text().splitlines()]
    if require_library and not any(r.get("library") for r in records):
        return False
    covered = 0
    for record in sorted((r for r in records if r.get("position") == position), key=lambda r: r["start"]):
        if record["start"] > covered:
            return False
        covered = max(covered, record["stop"])
    return covered >= length



def loaded_native_skills(events: Path) -> set[str]:
    """Only successful native loads in this main session count as evidence reads."""
    if not events.exists():
        return set()
    calls, loaded = {}, set()
    def blocks(value):
        if isinstance(value, dict):
            yield value
            for child in value.values():
                yield from blocks(child)
        elif isinstance(value, list):
            for child in value:
                yield from blocks(child)
    for line in events.read_text().splitlines():
        event = json.loads(line)
        data = event.get("data", {})
        if event["type"] == "tool/call" and data.get("name") == "skill":
            args = data.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    continue
            if isinstance(args, dict) and isinstance(args.get("name"), str):
                calls[data.get("callId", data.get("id"))] = args["name"]
        elif event["type"] == "tool/result":
            message = data.get("message", {})
            call_id = message.get("source", {}).get("callId")
            name = calls.get(call_id)
            parts = list(blocks(message.get("content", [])))
            if name and not data.get("error") and not any(x.get("isError") for x in parts):
                marker = f'<skill_content name="{name}">'
                if any(marker in x.get("text", "") for x in parts):
                    loaded.add(name)
    return loaded

def main() -> None:
    from mcp.server.fastmcp import FastMCP
    from .workshop import SkillWorkshop

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context", type=Path)
    parser.add_argument("--explicit-interface", action="store_true")
    args = parser.parse_args()
    reader = FeedbackReader(json.loads(args.context.read_text()), args.context.parent / "access.jsonl")
    workshop = SkillWorkshop(reader.context, args.context.parent)
    mcp = FastMCP("training-feedback")

    def register(**kwargs):
        def decorate(function):
            if args.explicit_interface:
                from .interface import explicit_annotations
                explicit_annotations(function)
            return mcp.tool(**kwargs)(function)
        return decorate

    @register(description=("Read a completed training case's submitted answer, correctness, and full trajectory. "
                          "No gold diagnosis is provided. Continue at next_offset until null. "
                          "Positions are zero-based; no future or holdout cases are accessible."
                          if reader.mode == "score-only-trajectory" else
                          "Read a completed training case's submitted answer, execution status, and full trajectory. "
                          "No correctness score or gold diagnosis is provided. Continue at next_offset until null. "
                          "Positions are zero-based; no future or holdout cases are accessible."
                          if reader.mode == "trajectory-only" else
                          "Read a completed training case's score, gold diagnosis, the guideline for that diagnosis, "
                          "and full trajectory. Continue at next_offset until null. No future or holdout cases are accessible."
                          if reader.mode == "score-gold-guideline-trajectory" else None))
    def read_case(position: int, offset: int = 0) -> dict:
        """Read a completed training case's score, gold diagnosis, and full trajectory.
        Continue at next_offset until null to read all actions and observations.
        Positions are zero-based. No future or holdout cases are accessible.
        """
        return reader.read_case(position, offset)

    if reader.context.get("skill_interface") != "native-v1":
        @mcp.tool()
        def read_library() -> dict:
            """Legacy interface: read every skill in full."""
            return reader.read_library()

    @mcp.tool()
    def list_history() -> list[dict]:
        """List all completed training cases available for optional review."""
        return reader.list_history()

    @register()
    def validate_skills(proposal: dict) -> dict:
        """Test a proposed library change without publishing it. Proposal has optional rationale
        and required changes (upsert: action/name/description/body; delete: action/name).
        Returns format errors or real Harness discovery/loading results. On failure,
        fix the proposal and call again. Empty changes means keep the current library.
        Each call applies to the current library, not the preceding candidate.
        """
        return workshop.validate_skills(proposal)

    @mcp.tool()
    def submit_skills(validation_id: str) -> dict:
        """Select a successfully tested candidate for publication when reflection finishes.
        Read the full current trajectory and load existing skills being changed first. A rejected submission
        can be repaired and retried. Only one successful submission is allowed.
        """
        return workshop.submit_skills(validation_id)

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
