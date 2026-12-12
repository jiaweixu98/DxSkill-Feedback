"""Assemble the restricted Harness profile and its model/tool adapters."""

import sys
from pathlib import Path
from urllib.parse import urlsplit

from .settings import HarnessSettings, render_prompt

ALLOWED_TOOLS = {"mcp__clinical__physical_examination", "mcp__clinical__laboratory_tests",
                 "mcp__clinical__imaging", "skill"}


def baseline_patch(root: Path, endpoint: str, settings: HarnessSettings, system_prompt: str | None = None) -> list[dict]:
    parsed = urlsplit(endpoint)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Baseline requires a local inference endpoint")
    patch = [{"id": key, "disabled": True} for key in [
        "persistent-bash", "persistent-pwsh", "llm-deepseek", "session-log-deepseek",
        "session-title", "deepseek-llm-api-extensions", "plugin-package-inventory-deepseek"]]
    patch.append({"id": "system-prompt", "config": {"personaPrefix": render_prompt(system_prompt, settings),
                  "includeHarnessIdentity": False, "includeRuntimeContext": False}})
    patch.append({"id": "agent-loop", "config": {"maxParallelToolCalls": 1, "agents": []}})
    patch.append({"insert": [
        {"id": "llm-local", "name": "@deepseek-ai/dsh-llm-pi-ai", "config": {
            "providers": {"local-qwen": {
                "api": "openai-completions", "apiKeyEnv": "LOCAL_LLM_API_KEY", "baseURL": endpoint,
                "retryPolicy": {"mode": "normal", "maxRetries": 0},
                "compat": {"thinkingFormat": "openai", "supportsReasoningEffort": settings.reasoning_effort is not None,
                           "supportsDeveloperRole": False, "maxTokensField": "max_tokens",
                           "requiresReasoningContentOnAssistantMessages": True},
                "models": [{"id": settings.model, "contextWindow": settings.context_window,
                            "maxTokens": settings.max_tokens,
                            **({"reasoningEfforts": {settings.reasoning_effort: settings.reasoning_effort}}
                               if settings.reasoning_effort is not None else {})}],
            }}}},
        {"id": "clinical-mcp", "name": "@deepseek-ai/dsh-mcp-client", "config": {
            "serverName": "clinical", "transport": "stdio", "command": sys.executable,
            "args": ["-m", "clinical_skill_loop.agent.mcp", str(root / "observations.json")],
            "failOnStartupError": True,
        }},
        {"id": "skills", "name": "@deepseek-ai/dsh-skill"},
        {"id": "skills-filesystem", "name": "@deepseek-ai/dsh-skill-filesystem", "config": {
            "includeDefaultRoots": False, "customSkillDirs": [str(root / "working-skills")],
            "watch": False,
        }},
        {"id": "tool-skill", "name": "@deepseek-ai/dsh-tool-skill"},
    ]})
    return patch
