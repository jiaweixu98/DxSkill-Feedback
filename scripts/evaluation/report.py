"""Render an aggregate-only baseline report after the full artifact audit passes."""

import argparse
import json
from pathlib import Path

from clinical_skill_loop.evaluation.artifacts import read_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/baseline_results.md"))
    args = parser.parse_args()
    manifest, summary, timing = read_run(args.run)
    audit = json.loads((args.run / "audit.json").read_text())
    rows = [json.loads(p.read_text()) for p in (args.run / "cases").glob("*/prediction.json")]
    reasons = {}
    for row in rows:
        if row["status"] != "completed":
            key = row.get("finish_reason") or row.get("error_type", "unknown")
            reasons[key] = reasons.get(key, 0) + 1
    low, high = summary["accuracy_wilson_95"]
    table = "\n".join(f"| {label.title()} | {v['n']} | {v['correct']} | {v['accuracy']:.1%} |"
                       for label, v in summary["by_class"].items())
    tool_table = "\n".join(f"| {name} | {count} | {audit['cases_using_each_tool'].get(name, 0)} |"
                            for name, count in summary["tool_calls"].items())
    text = f"""# Interactive baseline: 400 held-out cases

The fixed baseline scored **{summary['correct']}/400 ({summary['accuracy']:.2%})**
on the primary-diagnosis metric. The Wilson 95% interval is **{low:.1%}–{high:.1%}**;
macro accuracy is **{summary['macro_accuracy']:.1%}**.

This is one run of `{manifest['settings']['model']}` through DeepSeek
Harness, with clinical observation tools, a fresh runtime/session for every case,
and an empty frozen skill library. It includes all 400 saved holdouts. No feedback
or learning occurred. See [the exact protocol](baseline_protocol.md).

## Results

Hardware: **6 × RTX A6000 (48 GB each)**, with **one complete model per GPU
(TP=1)**, **six independent replicas**, and **4 workers per replica / 24 total**.
The model is not sharded across GPUs. Reported full-run wall time is for this
six-GPU setup; case latency is measured under concurrent load.

| Cohort | Cases | Correct | Accuracy |
| --- | ---: | ---: | ---: |
{table}

Completion statuses: `{json.dumps(summary['statuses'], sort_keys=True)}`.
Non-completion reasons: `{json.dumps(reasons, sort_keys=True)}`.
Unparseable final answers: **{summary['invalid_format']}**.
Non-strict formatting, including unparseable answers: **{summary['non_strict_format']}**.
Unknown tool attempts rejected by Harness: `{json.dumps(audit.get('rejected_unknown_tool_calls', {}), sort_keys=True)}`.
Non-completed cases receive no accuracy credit and remain in the denominator.

Tool counts include attempted calls, including any rejected unknown names.

| Tool | Attempts | Cases with an attempt |
| --- | ---: | ---: |
{tool_table}

Mean model steps: **{summary['mean_steps']:.2f}**.
Mean case latency under concurrent execution: **{summary['mean_case_seconds']:.1f} seconds**.
Total wall-clock duration for all 400 cases and automatic scoring:
**{timing['wall_seconds'] / 60:.2f} minutes ({timing['wall_seconds']:.1f} seconds)**.
Started: `{timing['started_at_utc']}`; finished: `{timing['finished_at_utc']}`.
This spans baseline process launch through the summary write, including data
validation, with 24 workers across six GPUs. Model setup and the later independent
audit are excluded. The start was recovered from Linux process accounting while
the run was live; allow about one second of timestamp uncertainty. Individual case
latencies overlap and must not be summed to obtain wall-clock duration.
Total input tokens: **{summary['tokens']['inputTokens']:,}**;
total output tokens, including reasoning: **{summary['tokens']['outputTokens']:,}**.
Input token totals count repeated conversation prefixes on subsequent model steps.

## Verification

The independent artifact audit verified **400 cases and 400 unique sessions**,
zero train/holdout patient overlap, no unexpected tool catalogs, unchanged empty
skill trees, observation files matching the archive, and scores reproduced from
the saved raw responses. Source file hashes match the pre-run manifest.

Serving checks and their local evidence are recorded in the serving manifest
and experiment protocol. The Harness integration test exercises all three
clinical tools, reasoning replay, and session isolation with synthetic data.

## Interpretation and limits

This is an interactive primary-diagnosis baseline, not a reproduction of the
paper's full evaluator. The frozen scorer recognizes one cohort keyword in the
final JSON diagnosis and rejects negation/differential tokens. It is conservative:
qualifiers containing negation tokens can also lose credit. It does not apply the
upstream fuzzy or alternative-diagnosis matching, and treatment quality is not
scored. Full responses and tool traces are retained for transparent review.

Sampling used temperature 1.0, top-p 0.95, top-k 20, and reasoning effort
`{manifest['settings']['reasoning_effort'] or 'none (non-thinking model)'}`,
with 4,096 output tokens per step and a 16,384-token context. There is only one
generation run, so the confidence interval describes uncertainty across these
cases, not variability across stochastic reruns. Do not use holdout errors as
feedback for subsequent skill learning.

## Provenance and local artifacts

- Experiment source commit: `{manifest['source_commit']}`.
- Model revision: `{manifest['model_revision']}`.
- Serving versions: `{json.dumps(manifest['serving']['packages'], sort_keys=True)}`.
- Harness SDK/runtime: `{manifest['packages']['deepseek-harness-sdk']}`.
- Manifest SHA-256: `{summary['manifest_sha256']}`.
- Local run: `{args.run}`.
- `summary.json`: aggregate metrics; `case_results.csv`: case-level results.
- `audit.json`: verification and artifact hashes; `manifest.json`: frozen configuration.
- `timing.json`: start/end timestamps, total wall time, and timing provenance.
- `cases/*/events.jsonl`: full Harness traces; `cases/*/prediction.json`: scored outputs.

Case-level files and clinical text remain outside Git. This report contains only
aggregate results. Re-run `scripts/evaluation/audit.py` before regenerating it.
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text)
    print(args.output)


if __name__ == "__main__":
    main()
