"""A fresh, restricted DeepSeek Harness runtime for every baseline case."""

import json
import signal
from contextlib import contextmanager, nullcontext
import shutil
import time
import uuid
from collections import Counter
from pathlib import Path

from .tools import Observations
from .trace import render_trace
from .skills import snapshot
from .settings import HarnessSettings, render_prompt
from .patch import ALLOWED_TOOLS, baseline_patch


@contextmanager
def wall_time_limit(seconds):
    """Bound unlimited reflection even while the SDK waits without notifications.

    Learning runs each lane in its own main-thread process. Never install this
    process-wide timer in diagnosis/evaluation worker threads.
    """
    def expired(signum, frame):
        raise TimeoutError("Case wall-time budget exhausted")
    previous = signal.signal(signal.SIGALRM, expired)
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        signal.signal(signal.SIGALRM, previous)
        raise RuntimeError("An existing wall-time alarm must not be overwritten")
    signal.setitimer(signal.ITIMER_REAL, max(0.001, seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class StepBudgetExceeded(RuntimeError):
    pass


def run_case(observations: Observations, root: Path, endpoint: str,
             settings: HarnessSettings = HarnessSettings(),
             system_prompt: str | None = None,
             skill_source: Path | None = None) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "observations.json").write_text(json.dumps(observations.to_dict()))
    return run_session(root, endpoint, settings, system_prompt,
                       "Patient history:\n" + observations.history,
                       skill_source=skill_source)


def run_session(root: Path, endpoint: str, settings: HarnessSettings,
                system_prompt: str | None, message: str, *,
                skill_source: Path | None = None, patch_factory=baseline_patch,
                allowed_tools: set[str] = ALLOWED_TOOLS) -> dict:
    """Run one fresh session with an explicit prompt, tool catalog, and skill copy."""
    from deepseek_harness import DeepSeekHarness

    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    runtime = root / ".runtime"
    runtime.mkdir()
    (runtime / "workspace").mkdir()
    if skill_source is None:
        (root / "working-skills").mkdir()
    else:
        # Validate before copying: a snapshot must never follow symlinks.
        snapshot(skill_source, root / "source-skills")
        shutil.copytree(root / "source-skills/skills", root / "working-skills")
    patch_path = root / "patch.yml"
    patch_path.write_text(json.dumps(patch_factory(root, endpoint, settings, system_prompt), indent=2))
    (root / "prompt.md").write_text(render_prompt(system_prompt, settings), encoding="utf-8")
    before = snapshot(root / "working-skills", root / "skills-before")
    session_id = "case-" + uuid.uuid4().hex
    started = time.monotonic()
    events = []
    result = {"session_id": session_id, "endpoint": endpoint, "status": "error",
              "final_response": "", "finish_reason": None}
    with (root / "events.jsonl").open("w") as trace:
        def record(notification):
            event = notification.payload.get("event")
            if notification.method != "session.event" or not isinstance(event, dict):
                return
            events.append(event)
            trace.write(json.dumps(event) + "\n")
            trace.flush()
            if event["type"] == "request/header" and "tools" in event["data"]["header"]:
                catalog = event["data"]["header"]["tools"]
                (root / "tools.json").write_text(json.dumps(catalog, indent=2) + "\n")
                visible = {t["name"] for t in event["data"]["header"]["tools"]}
                if visible != allowed_tools:
                    raise RuntimeError(f"Unexpected model tool catalog: {sorted(visible)}")
            if not settings.unlimited_steps and event["type"] == "step/start" and event["data"]["step"] > settings.max_steps:
                raise StepBudgetExceeded("Model step budget exhausted")
            if time.monotonic() - started > settings.timeout_seconds:
                raise TimeoutError("Case wall-time budget exhausted")

        try:
            with (wall_time_limit(settings.timeout_seconds - (time.monotonic() - started))
                  if settings.unlimited_steps else nullcontext()), DeepSeekHarness(
                dsh_home=str(runtime / "home"), cwd=str(runtime / "workspace"), profile="sdk-minimal",
                patches=(str(patch_path),), provider="local-qwen", model=settings.model,
                reasoning_effort=settings.reasoning_effort, max_tokens=settings.max_tokens,
                env={"LOCAL_LLM_API_KEY": "local", "DSH_AGENTS_HOME": str(runtime / "empty-agents")},
                initialize_timeout_seconds=60, request_timeout_seconds=settings.timeout_seconds,
            ) as harness:
                output = harness.run(message,
                                     session_id=session_id, on_notification=record)
            result.update(final_response=output.final_response, finish_reason=output.finish_reason,
                          status="completed" if output.finish_reason == "completed" else "incomplete")
        except Exception as exc:
            result.update(error_type=type(exc).__name__, error=str(exc))
    if settings.unlimited_steps and result["status"] == "incomplete":
        for event in reversed(events):
            if event["type"] == "turn/end":
                failure = event.get("data", {}).get("reason", {}).get("error", {})
                if failure.get("code") == "CONTEXT_WINDOW_EXCEEDED":
                    result.update(status="error", error_type="ContextBudgetExceeded",
                                  error=failure.get("message", "Context window exceeded"))
                break
    after = snapshot(root / "working-skills", root / "skills-after")
    result.update(elapsed_seconds=round(time.monotonic() - started, 3),
                  skill_hash_before=before["tree_sha256"], skill_hash_after=after["tree_sha256"],
                  steps=sum(e["type"] == "step/start" for e in events),
                  tool_calls=dict(Counter(e["data"]["name"] for e in events if e["type"] == "tool/call")),
                  usage={key: sum(e["data"].get("usage", {}).get(key, 0) for e in events
                                  if e["type"] == "assistant/message")
                         for key in ("inputTokens", "outputTokens", "totalTokens")})
    if before != after:
        result.update(status="error", error="Frozen session skills changed")
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    render_trace(root)
    # Harness has exited and durable evidence is saved. Its generated module
    # shims are reproducible; retain profiles, sessions and workspace for debugging.
    try:
        shutil.rmtree(runtime / "home/profiles/node_modules")
    except FileNotFoundError:
        pass  # Initialization may have failed before creating the shims.
    except OSError as exc:
        # A housekeeping failure must not invalidate a scored session.
        result["runtime_cleanup_error"] = str(exc)
        (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
