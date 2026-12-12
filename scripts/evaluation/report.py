"""Render aggregate metrics for an audited empty or frozen skill library."""

import argparse
import json
from pathlib import Path

from clinical_skill_loop.agent.patch import ALLOWED_TOOLS
from clinical_skill_loop.evaluation.artifacts import read_run


def render_report(root: Path) -> str:
    manifest, summary, timing = read_run(root)
    audit = json.loads((root / "audit.json").read_text())
    settings = manifest["settings"]
    serving = manifest["serving"]
    library = manifest["skills"]
    if library == "frozen-library":
        library += " (" + manifest["skill_manifest"]["tree_sha256"] + ")"
    low, high = summary["accuracy_wilson_95"]
    replicas = len(manifest["endpoints"])
    workers = manifest["workers_per_endpoint"]
    lines = [
        "# DxSkill evaluation",
        "",
        f"**{summary['correct']}/{summary['cases']} correct ({summary['accuracy']:.2%})** "
        f"on primary diagnosis with `{settings['model']}`.",
        f"The Wilson 95% interval is {low:.1%}–{high:.1%}. "
        f"Macro accuracy is {summary['macro_accuracy']:.1%}.",
        "The interval describes uncertainty across cases in one run. "
        "It does not measure variation across training runs.",
        "",
        "| Cohort | Cases | Correct | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, group in summary["by_class"].items():
        accuracy = f"{group['accuracy']:.1%}" if group["n"] else "n/a"
        lines.append(f"| {label.title()} | {group['n']} | {group['correct']} | {accuracy} |")
    lines += [
        "",
        "## Completion and tool use",
        "",
        f"Completed {summary['statuses'].get('completed', 0)} of {summary['cases']} cases. "
        "Unfinished cases count as incorrect. Treatment quality is outside the score.",
        f"The scorer flagged {summary['non_strict_format']} non-strict answers, "
        f"including {summary['invalid_format']} invalid answers.",
        "",
        "| Tool | Attempts | Cases with an attempt |",
        "| --- | ---: | ---: |",
    ]
    for name, count in sorted(summary["tool_calls"].items()):
        if name in ALLOWED_TOOLS:
            lines.append(f"| {name} | {count} | {audit['cases_using_each_tool'].get(name, 0)} |")
    unknown = sum(n for name, n in summary["tool_calls"].items() if name not in ALLOWED_TOOLS)
    if unknown:
        lines.append(f"| Other attempts | {unknown} | — |")
    lines += [
        "",
        "## Run configuration",
        "",
        f"- Partition — {'test' if manifest['partition'] == 'holdout' else manifest['partition']}",
        f"- Skill library — {library}",
        f"- Model revision — `{manifest['model_revision']}`",
        f"- Engine seed — {serving.get('engine_seed', 'unrecorded')}",
        f"- Context limit — {settings['context_window']:,} tokens",
        f"- Output limit — {settings['max_tokens']:,} tokens per step",
        f"- Reasoning effort — {settings.get('reasoning_effort') or 'none'}",
        f"- GPUs — {serving.get('gpu_count', 'unrecorded')}",
        f"- Replicas — {replicas}",
        f"- Workers — {workers} per replica, {replicas * workers} total",
        f"- Wall time — {timing['wall_seconds']:.1f} seconds",
        f"- Mean case time — {summary['mean_case_seconds']:.1f} seconds",
        f"- Mean steps — {summary['mean_steps']:.2f}",
        f"- Tokens — {summary['tokens']['inputTokens']:,} input, "
        f"{summary['tokens']['outputTokens']:,} output",
        "",
        "## Verification",
        "",
        f"The audit verified {audit['verified_cases']} cases and "
        f"{audit['unique_sessions']} distinct sessions.",
        "",
        f"- Source commit — `{manifest['source_commit']}`",
        f"- Manifest SHA-256 — `{summary['manifest_sha256']}`",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/baseline_results.md"))
    args = parser.parse_args()
    text = render_report(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
