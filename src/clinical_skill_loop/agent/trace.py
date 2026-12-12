"""Render a complete session trace as readable Markdown without dropping content."""

import argparse
import json
from pathlib import Path


def render_trace(directory: Path) -> Path:
    lines = ["# Agent session trace", "", "Derived from [events.jsonl](events.jsonl). "
             "All emitted model content and tool actions/results are retained; "
             "transport headers and duplicate streaming frames are omitted.", ""]
    patch = json.loads((directory / "patch.yml").read_text())
    prompt = next(p["config"]["personaPrefix"] for p in patch if p.get("id") == "system-prompt")
    lines.extend(["## System prompt", "", prompt, ""])
    for raw in (directory / "events.jsonl").read_text().splitlines():
        event = json.loads(raw)
        kind, data = event["type"], event["data"]
        if kind not in {"user/message", "assistant/message", "tool/call", "tool/result", "turn/end"}:
            continue
        lines.extend([f"## {kind} · event {event.get('seq', '?')}", ""])
        if kind in {"user/message", "assistant/message", "tool/result"}:
            message = data.get("message", data)
            for block in message.get("content", []):
                if block.get("type") in {"text", "thinking", "reasoning"} and isinstance(block.get("text"), str):
                    lines.extend([f"**{block['type']}**", "", block["text"], ""])
                else:
                    lines.extend(["````json", json.dumps(block, indent=2, ensure_ascii=False), "````", ""])
            if data.get("error"):
                lines.extend(["````json", json.dumps(data["error"], indent=2), "````", ""])
        else:
            lines.extend(["````json", json.dumps(data, indent=2, ensure_ascii=False), "````", ""])
    output = directory / "trace.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    print(render_trace(parser.parse_args().session))
