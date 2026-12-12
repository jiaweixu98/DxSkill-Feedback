"""Synthetic stability and throughput check, without clinical records."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    parser.add_argument("--requests", type=int, default=24)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def request(i):
        a, b = i + 13, i + 7
        padding = "reference " * [0, 512, 4096, 8192][i % 4]
        payload = {"model": args.model, "temperature": 0, "seed": 42 + i,
                   "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False},
                   "messages": [{"role": "user", "content": padding +
                                 f"\nWhat is {a}+{b}? Reply with only the integer."}]}
        start = time.monotonic()
        try:
            req = Request(args.endpoint + "/chat/completions", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=180) as stream:
                result = json.load(stream)
            choice = result["choices"][0]
            return {"i": i, "seconds": time.monotonic() - start, "usage": result["usage"],
                    "ok": choice["finish_reason"] == "stop" and choice["message"]["content"].strip() == str(a+b)}
        except Exception as exc:
            return {"i": i, "ok": False, "error": str(exc), "seconds": time.monotonic() - start}

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(request, range(args.requests)))
    summary = {"endpoint": args.endpoint, "concurrency": args.concurrency, "requests": results,
               "passed": sum(r["ok"] for r in results), "total": len(results),
               "wall_seconds": time.monotonic() - start}
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "requests"}, indent=2))
    if summary["passed"] != summary["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
