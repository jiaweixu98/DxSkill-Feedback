"""Generate a local, linked experiment index from saved artifacts."""

import difflib
import json
from pathlib import Path


def write_index(root: Path, steps: list[dict]) -> None:
    lines = ["# Sequential skill-learning run", "",
             "[Manifest](manifest.json) · [Solve prompt](solve-prompt.md) · "
             "[Reflection prompt](reflection-prompt.md) · [Step records](steps.json)", "",
             "Each row is one completed training case. Versions change only when skill content changes.", "",
             "| Case | Correct | Skills before → after | Update | Solve | Reflection | Changes |",
             "| ---: | :---: | --- | --- | --- | --- | --- |"]
    for row in steps:
        position = row["position"]
        prefix = f"steps/{position:04d}"
        before, after = row["version_before"], row["version_after"]
        reflection_links = (f"[prompt]({prefix}/reflection/prompt.md), [tools]({prefix}/reflection/tools.json), "
                            f"[trace]({prefix}/reflection/trace.md), [decision]({prefix}/reflection/result.json), "
                            f"[attempts]({prefix}/reflection/attempts/)")
        if row.get("reflection_status") == "skipped":
            reflection_links = f"Skipped: teacher max-tokens ([result]({prefix}/teacher/result.json))"
        lines.append(f"| {position + 1} | {row['correct']} | [v{before}](skills/v{before}/skills/) → "
                     f"[v{after}](skills/v{after}/skills/) | {row['update_status']} | "
                     f"[prompt]({prefix}/solve/prompt.md), [tools]({prefix}/solve/tools.json), "
                     f"[trace]({prefix}/solve/trace.md), [score]({prefix}/solve/prediction.json) | "
                     f"{reflection_links} | "
                     f"[diff]({prefix}/skills.diff) |")
    lines.extend(["", "## Checkpoints", "", "[Evaluation plan](checkpoints.json)", "",
                  "Empty libraries reuse the existing baseline; duplicate library hashes share one holdout evaluation.", ""])
    (root / "index.md").write_text("\n".join(lines), encoding="utf-8")


def write_diff(before: Path, after: Path, output: Path) -> None:
    paths = {p.relative_to(before) for p in before.rglob("SKILL.md")} | {
        p.relative_to(after) for p in after.rglob("SKILL.md")}
    lines = []
    for relative in sorted(paths):
        a, b = before / relative, after / relative
        lines.extend(difflib.unified_diff(a.read_text().splitlines(True) if a.exists() else [],
                                         b.read_text().splitlines(True) if b.exists() else [],
                                         fromfile=f"before/{relative}", tofile=f"after/{relative}"))
    output.write_text("".join(lines) or "No skill changes.\n", encoding="utf-8")


def write_training_summary(root: Path, steps: list[dict], summary: dict) -> None:
    """Summarize version chronology and every incorrect case without copying records."""
    created = [s for s in steps if s["update_status"] == "accepted"]
    wrong = [s for s in steps if not s["correct"]]
    candidates = []
    for cutoff in (max(1, len(steps) // 4), max(1, len(steps) // 2), len(steps)):
        eligible = [s for s in steps if s["training_cases"] <= cutoff and s["version_after"] > 0]
        if eligible:
            version = eligible[-1]["version_after"]
            if version not in candidates:
                candidates.append(version)
    if len(candidates) < 2 and len(created) > 1:
        candidates = sorted(set([created[0]["version_after"], *candidates]))
    lines = ["# Training results", "", f"- Completed cases: **{summary['training_cases']}**",
             f"- Training diagnosis accuracy: **{summary['accuracy']:.2%}** (not holdout accuracy)",
             f"- New skill versions: **{summary['skill_versions']}**; v0 is the initial empty library.",
             f"- Rejected updates: **{summary['rejected_updates']}**",
             f"- Policy-blocked updates: **{summary.get('policy_blocked_updates', 0)}**",
             f"- Training wall time: **{summary['elapsed_seconds']:.1f} seconds**",
             f"- Candidate versions for review before holdout: **{', '.join('v' + str(v) for v in candidates) or 'None'}**",
             "", "[All case traces and prompts](index.md) · [Raw summary](summary.json) · [Audit](audit.json)",
             "", "## Version chronology", "",
             "| Version | Created after case | Skill count | Changed files | Diff |",
             "| --- | ---: | ---: | --- | --- |"]
    previous = json.loads((root / "skills/v0/manifest.json").read_text())["files"]
    for step in created:
        version = step["version_after"]
        current = json.loads((root / f"skills/v{version}/manifest.json").read_text())["files"]
        changed = [name for name in sorted(set(previous) | set(current)) if previous.get(name) != current.get(name)]
        names = ", ".join(name.removesuffix("/SKILL.md") for name in changed)
        lines.append(f"| [v{version}](skills/v{version}/skills/) | {step['training_cases']} | {len(current)} | {names} | "
                     f"[diff](steps/{step['position']:04d}/skills.diff) |")
        previous = current
    lines.extend(["", "## Incorrect cases and learning decisions", "",
                  "A wrong diagnosis can lead to a new skill, a revision, or a justified no-change decision. "
                  "Rejected updates are reported separately from intentional no-change decisions.", "",
                  "| Case | Update | Version before → after | Reflection | Validation attempts |",
                  "| ---: | --- | --- | --- | --- |"])
    for step in wrong:
        prefix = f"steps/{step['position']:04d}"
        if step.get("reflection_status") == "skipped":
            lines.append(f"| {step['training_cases']} | {step['update_status']} | v{step['version_before']} → v{step['version_after']} | "
                         f"Skipped: [teacher result]({prefix}/teacher/result.json) | 0 |")
            continue
        lines.append(f"| {step['training_cases']} | {step['update_status']} | v{step['version_before']} → v{step['version_after']} | "
                     f"[full trace]({prefix}/reflection/trace.md) | [attempts]({prefix}/reflection/attempts/) |")
    (root / "training.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
