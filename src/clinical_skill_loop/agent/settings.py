"""Agent budgets and prompt rendering, independent of the Harness runtime."""

from dataclasses import dataclass
from importlib.resources import files


@dataclass(frozen=True)
class HarnessSettings:
    model: str = "Qwen/Qwen3.8-27B-FP8"
    reasoning_effort: str | None = "low"
    max_tokens: int = 4096
    context_window: int = 16384
    max_steps: int = 20
    timeout_seconds: float = 900
    unlimited_steps: bool = False


def render_prompt(template: str | None, settings: HarnessSettings) -> str:
    if template is None:
        template = files("clinical_skill_loop.agent").joinpath("prompts/system.md").read_text(encoding="utf-8")
    if not template.strip():
        raise ValueError("System prompt must not be empty")
    if settings.unlimited_steps:
        template = template.replace("context, output, wall time and {{max_steps}} steps are finite.",
                                    "context, output and wall time are finite; there is no model-step limit.")
        template = template.replace("You have at most {{max_steps}} model steps.",
                                    "There is no model-step limit; the wall-time, context and output budgets still apply.")
    return template.replace("{{max_steps}}", str(settings.max_steps))
