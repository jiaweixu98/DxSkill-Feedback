"""Bind each agent phase to its recorded model server and protect resume settings."""

from urllib.parse import urlsplit


def validate_serving(serving, config, endpoint):
    model = serving["model_manifest"]
    if model["model"] != config.agent.model or model["revision"] != config.model_revision:
        raise ValueError("Serving model or revision differs from the agent configuration")
    parsed = urlsplit(endpoint)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Expected a local inference endpoint")
    matches = []
    for server in serving["servers"]:
        argv = server["argv"]
        def option(name):
            return argv[argv.index(name) + 1]
        if int(option("--port")) != (parsed.port or 80):
            continue
        if option("--served-model-name") != config.agent.model or option("--revision") != config.model_revision:
            raise ValueError("Recorded server arguments differ from the configured model")
        if int(option("--max-model-len")) < config.agent.context_window:
            raise ValueError("Server context is smaller than the agent context")
        if int(option("--seed")) != serving["engine_seed"]:
            raise ValueError("Recorded engine seed differs from the server arguments")
        matches.append(server)
    if len(matches) != 1:
        raise ValueError("Endpoint does not identify exactly one recorded server")
    defaults = serving["generation_defaults"]
    if defaults.get("enable_thinking") != (config.agent.reasoning_effort is not None):
        raise ValueError("Serving thinking setting differs from the agent configuration")


def check_serving_resume(saved, current):
    stable = ("packages", "driver", "model_manifest", "engine_seed", "generation_defaults",
              "gpu_count", "replicas", "tensor_parallel_sizes")
    if any(saved.get(k) != current.get(k) for k in stable):
        raise ValueError("Resume serving model, seed, software, or hardware differs")
    def settings(value):
        return [{k: v for k, v in server.items() if k != "pid"} for server in value["servers"]]
    if settings(saved) != settings(current):
        raise ValueError("Resume model-server arguments or GPU assignments differ")


def validate_phase_connection(patch, result, settings, endpoint):
    plugins = [plugin for entry in patch for plugin in entry.get("insert", [])]
    provider = next(p for p in plugins if p["id"] == "llm-local")["config"]["providers"]["local-qwen"]
    if provider["baseURL"] != endpoint or result["endpoint"] != endpoint:
        raise ValueError("Agent phase used a different endpoint")
    model = provider["models"][0]
    if (model["id"], model["contextWindow"], model["maxTokens"]) != (
            settings["model"], settings["context_window"], settings["max_tokens"]):
        raise ValueError("Agent phase used different model or token budgets")
    effort = settings["reasoning_effort"]
    if provider["compat"]["supportsReasoningEffort"] != (effort is not None):
        raise ValueError("Agent phase used a different thinking mode")
    if effort is not None and model.get("reasoningEfforts") != {effort: effort}:
        raise ValueError("Agent phase used a different reasoning effort")
