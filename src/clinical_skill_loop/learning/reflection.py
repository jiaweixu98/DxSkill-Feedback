"""Run post-answer reflection through the configured model and DeepSeek Harness."""

import json
import sys
from pathlib import Path

from ..agent.harness import run_session
from ..agent.patch import baseline_patch
from ..agent.settings import HarnessSettings
from .feedback import visible_prediction
from .library import library_stats

REFLECTION_TOOLS = {"mcp__feedback__read_case", "skill", "mcp__feedback__list_history",
                    "mcp__feedback__validate_skills", "mcp__feedback__submit_skills"}


def reflection_patch(root, endpoint, settings, prompt):
    patch = baseline_patch(root, endpoint, settings, prompt)
    plugins = patch[-1]["insert"]
    plugins[:] = [plugin for plugin in plugins if plugin["id"] != "clinical-mcp"]
    plugins.append({"id": "feedback-mcp", "name": "@deepseek-ai/dsh-mcp-client", "config": {
        "serverName": "feedback", "transport": "stdio", "command": sys.executable,
        "args": ["-m", "clinical_skill_loop.learning.feedback", str(root / "context.json")]
                + (["--explicit-interface"] if settings.model == "google/gemma-4-12B-it" else []),
        "failOnStartupError": True}})
    return patch


def reflect(root: Path, endpoint: str, settings: HarnessSettings, prompt: str,
            cases: list[Path], library: Path, *, feedback_mode="score-gold-trajectory", teacher_advice=None) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    context = {"cases": [str(p.resolve()) for p in cases], "library": str(library.resolve()), "skill_interface": "native-v1"}
    if feedback_mode != "score-gold-trajectory":
        context["feedback_mode"] = feedback_mode
    (root / "context.json").write_text(json.dumps(context, indent=2) + "\n")
    prediction = json.loads((cases[-1] / "prediction.json").read_text())
    prediction = visible_prediction(prediction, feedback_mode)
    introduction = ("The correctness feedback follows; no gold diagnosis is provided:\n"
                    if feedback_mode == "score-only-trajectory" else
                    "Your submitted answer and execution status follow; no correctness score or gold diagnosis is provided:\n"
                    if feedback_mode == "trajectory-only" else "The score and gold diagnosis follow:\n")
    stats = library_stats(library)
    message = (f"Reflect on completed training case at position {len(cases) - 1}. "
               "Read its full trajectory with read_case. Review the native skill catalog, then "
               "load relevant full instructions with skill(name). Load an existing skill before editing or deleting it. "
               f"Current library: {stats['skill_count']} skills, {stats['total_bytes']} UTF-8 bytes; "
               f"maximum {stats['max_skills']} skills, {stats['remaining_slots']} slots remaining. "
               "No total-byte cap; context, output and step budgets still apply. "
               "Use validate_skills and submit_skills to submit your decision, including no-change decisions. "
               + introduction + json.dumps(prediction, indent=2))
    if teacher_advice is not None:
        (root / "teacher-advice.json").write_text(json.dumps(teacher_advice, indent=2), encoding="utf-8")
        message += ("\nTeacher advice follows. Verify it against the trajectory and native skills; "
                    "you decide the actual update and may disagree:\n" + json.dumps(teacher_advice, indent=2))
    (root / "input.md").write_text(message, encoding="utf-8")
    return run_session(root, endpoint, settings, prompt, message,
                       skill_source=library, patch_factory=reflection_patch, allowed_tools=REFLECTION_TOOLS)
