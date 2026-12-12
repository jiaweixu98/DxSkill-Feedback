"""Small client for local inference smoke tests; serving stays in a separate environment."""

import json
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def smoke_test(base_url: str, model: str, timeout: float = 60) -> dict:
    """Send only a fixed synthetic prompt to a loopback model server."""
    parsed = urlsplit(base_url)
    if (parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Smoke tests require an unauthenticated loopback HTTP endpoint")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the word READY."}],
        "max_tokens": 32,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = Request(base_url.rstrip("/") + "/chat/completions",
                      data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    with opener.open(request, timeout=timeout) as response:
        result = json.load(response)
    choice = result["choices"][0]
    content = choice["message"].get("content")
    if choice.get("finish_reason") != "stop" or not isinstance(content, str) or not content.strip():
        raise ValueError("Server did not return a completed text response")
    return {"model": result.get("model"), "content": content,
            "finish_reason": choice["finish_reason"], "usage": result.get("usage")}
