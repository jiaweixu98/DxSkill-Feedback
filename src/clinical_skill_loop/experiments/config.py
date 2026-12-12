"""Load a small TOML experiment configuration without importing the runtime."""

from dataclasses import dataclass, fields
from pathlib import Path
import math
import tomllib

from ..agent.settings import HarnessSettings


@dataclass(frozen=True)
class ExperimentConfig:
    agent: HarnessSettings
    model_revision: str
    prompt_template: str


def load_config(path: Path) -> ExperimentConfig:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    if set(raw) != {"agent", "model_revision", "prompt"}:
        raise ValueError("Config must contain agent, model_revision, and prompt")
    values = dict(raw["agent"])
    unknown = set(values) - {f.name for f in fields(HarnessSettings)}
    if unknown:
        raise ValueError(f"Unknown agent settings: {sorted(unknown)}")
    if not isinstance(values.get("model"), str) or not values["model"].strip():
        raise ValueError("Set an explicit agent model")
    if not isinstance(raw["model_revision"], str) or not raw["model_revision"].strip():
        raise ValueError("Pin model_revision in the configuration")
    effort = values.get("reasoning_effort", "low")
    if effort not in {"low", "none"}:
        raise ValueError("reasoning_effort must be low or none")
    values["reasoning_effort"] = None if effort == "none" else effort
    if type(values.get("unlimited_steps", False)) is not bool:
        raise ValueError("unlimited_steps must be a boolean")
    settings = HarnessSettings(**values)
    for name in ("max_tokens", "context_window", "max_steps"):
        value = getattr(settings, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if (type(settings.timeout_seconds) not in {int, float}
            or not math.isfinite(settings.timeout_seconds) or settings.timeout_seconds <= 0):
        raise ValueError("timeout_seconds must be positive and finite")
    if settings.max_tokens > settings.context_window:
        raise ValueError("max_tokens must not exceed context_window")
    if not isinstance(raw["prompt"], str) or not raw["prompt"]:
        raise ValueError("Set a prompt file path")
    prompt_path = path.parent / Path(raw["prompt"]).expanduser()
    template = prompt_path.read_text(encoding="utf-8")
    if not template.strip():
        raise ValueError("System prompt must not be empty")
    return ExperimentConfig(settings, raw["model_revision"], template)
