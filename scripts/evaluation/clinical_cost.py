"""Apply the paper's fixed request prices to an audited evaluation on the test set."""

import argparse
import json
from pathlib import Path
from statistics import mean

from clinical_skill_loop.data.archive import sha256_file
from scripts.evaluation.clinical_cost_prices import MAP, RATES, image_price, norm, reduce_codes


def price(events):
    """Bill the request, even if the simulator could not return that test."""
    visits = 1
    same_visit = True
    lab = imaging = upper = 0.0
    missing = requested = 0
    for event in events:
        if event["type"] != "tool/call":
            continue
        data = event["data"]
        name = data["name"]
        if not name.startswith("mcp__clinical__"):
            continue
        args = data["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        if name == "mcp__clinical__physical_examination":
            visits += int(not same_visit)
            same_visit = True
        elif name == "mcp__clinical__laboratory_tests":
            codes = set()
            for test in args["tests"]:
                requested += 1
                mapped = MAP.get(norm(test))
                if mapped is None:
                    missing += 1
                else:
                    codes.update(mapped)
            lab += sum(RATES[code] for code in sorted(reduce_codes(codes)))
            same_visit = False
        elif name == "mcp__clinical__imaging":
            item = image_price(args.get("region", ""), args["modality"])
            if item is None:
                raise ValueError(
                    "Unmapped imaging request. Review the local mapping before reporting costs."
                )
            imaging += item[1]
            upper += item[2]
            same_visit = False
        else:
            raise ValueError("Unexpected clinical tool. Check the local tool catalog.")
    visit = visits * 300
    return {
        "visit_usd": visit,
        "lab_usd": lab,
        "imaging_usd": imaging,
        "total_usd": visit + lab + imaging,
        "flat_visit_usd": 300 + lab + imaging,
        "high_contrast_usd": visit + lab + upper,
        "lab_names": requested,
        "unpriced_lab_names": missing,
    }


def summarize(run):
    audit = json.loads((run / "audit.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    count = audit["verified_cases"]
    if (
        manifest["partition"] != "holdout"
        or count != len(manifest["cases"])
        or not count
        or sha256_file(run / "manifest.json") != audit["manifest_sha256"]
    ):
        raise ValueError("Expected a complete audited test set manifest")
    rows = []
    for index in range(count):
        event_path = f"cases/{index:04d}/events.jsonl"
        path = run / event_path
        if sha256_file(path) != audit["artifact_sha256"][event_path]:
            raise ValueError("An event file has changed since the audit")
        with path.open() as stream:
            rows.append(price(json.loads(line) for line in stream))
    costs = {key: mean(row[key] for row in rows) for key in rows[0] if key.endswith("_usd")}
    return {
        "attempts": count,
        "mean_per_attempt": costs,
        **{key: sum(row[key] for row in rows) for key in ("lab_names", "unpriced_lab_names")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(summarize(parser.parse_args().run), indent=2))
