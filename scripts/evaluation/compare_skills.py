"""Compare audited skill checkpoints across two inference seeds."""

import argparse
import json
from pathlib import Path

from clinical_skill_loop.evaluation.artifacts import read_run
from clinical_skill_loop.agent.skills import verify_snapshot


def check_holdout(manifest, reference):
    """Allow an expanded training split only when the actual holdout is unchanged."""
    identity = (manifest["archive_sha256"], manifest["cases"])
    if manifest["partition"] != "holdout" or (reference is not None and identity != reference):
        raise ValueError("Holdout archive or ordered cases differ")
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    args = parser.parse_args()
    root = args.training.resolve()
    plans = {seed: json.loads((root / f"evaluation-seed{seed}.json").read_text()) for seed in (0, 1)}
    versions = [c["version"] for c in plans[0]]
    if versions != [c["version"] for c in plans[1]]:
        raise ValueError("Both seeds must evaluate the same versions in the same order")
    rows = []
    holdout_identity = None
    split_hashes = set()
    for a, b in zip(plans[0], plans[1]):
        if a["tree_sha256"] != b["tree_sha256"]:
            raise ValueError("Skill contents differ between seeds")
        if verify_snapshot(root / f"skills/v{a['version']}")["tree_sha256"] != a["tree_sha256"]:
            raise ValueError("Skill snapshot differs from evaluated checkpoint")
        row = {"version": a["version"], "created_after_case": a["training_cases"],
               "tree_sha256": a["tree_sha256"], "seeds": {}}
        for seed, checkpoint in enumerate((a, b)):
            directory = Path(checkpoint["result"]["run"])
            manifest, summary, timing = read_run(directory)
            if manifest["serving"].get("engine_seed", 0) != seed:
                raise ValueError("Wrong inference seed")
            holdout_identity = check_holdout(manifest, holdout_identity)
            split_hashes.add(manifest["split_sha256"])
            if a["version"] == 0:
                if manifest["skills"] != "empty-frozen":
                    raise ValueError("Baseline is not empty")
            elif manifest.get("skill_manifest", {}).get("tree_sha256") != a["tree_sha256"]:
                raise ValueError("Evaluation used a different skill library")
            audit = json.loads((directory / "audit.json").read_text())
            row["seeds"][str(seed)] = {"run": str(directory), "accuracy": summary["accuracy"],
                "correct": summary["correct"], "cases": summary["cases"], "statuses": summary["statuses"],
                "wall_seconds": timing["wall_seconds"], "by_class": summary["by_class"],
                "cases_calling_skill": audit["cases_using_each_tool"].get("skill", 0),
                **{k: checkpoint["result"][k] for k in ("gpu_count", "replicas", "tensor_parallel_sizes", "workers_per_endpoint")}}
        row["mean_accuracy"] = sum(s["accuracy"] for s in row["seeds"].values()) / 2
        row["mean_wall_seconds"] = sum(s["wall_seconds"] for s in row["seeds"].values()) / 2
        rows.append(row)
    baseline_accuracy = rows[0]["mean_accuracy"]
    if rows[0]["version"] != 0:
        raise ValueError("The first row must be the reused empty-skill baseline")
    training_manifest = json.loads((root / "manifest.json").read_text())
    training_serving = training_manifest["serving"]
    lines = ["# Two-seed skill comparison", "",
             f"Training used {training_serving['gpu_count']} GPU(s), {training_serving['replicas']} replica(s), "
             f"TP sizes {training_serving['tensor_parallel_sizes']}, with cases processed sequentially.", "",
             "One sequential training run; the same 400 held-out patients evaluated with inference engine seeds 0 and 1. "
             "Empty-skill results reuse the original baseline. No holdout feedback or skill updates.", "",
             "| Library | Created after training case | Seed 0 | Seed 1 | Mean accuracy | Delta | Mean seconds |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        row["delta_percentage_points"] = (row["mean_accuracy"] - baseline_accuracy) * 100
        s0, s1 = row["seeds"]["0"], row["seeds"]["1"]
        lines.append(f"| v{row['version']} | {row['created_after_case']} | {s0['correct']}/400 ({s0['accuracy']:.2%}) | "
                     f"{s1['correct']}/400 ({s1['accuracy']:.2%}) | {row['mean_accuracy']:.3%} | "
                     f"{row['delta_percentage_points']:+.3f} pp | {row['mean_wall_seconds']:.1f} |")
    lines.extend(["", "## Actual serving configuration", "",
                  "| Library | Seed | GPUs | Replicas | TP per replica | Workers per replica | Cases attempting skill calls |",
                  "| --- | ---: | ---: | ---: | --- | ---: | ---: |"])
    for row in rows:
        for seed, s in row["seeds"].items():
            lines.append(f"| v{row['version']} | {seed} | {s['gpu_count']} | {s['replicas']} | "
                         f"{s['tensor_parallel_sizes']} | {s['workers_per_endpoint']} | {s['cases_calling_skill']} |")
    training_summary = json.loads((root / "summary.json").read_text())
    lines.extend(["", "## Interpretation limits", "",
                  "- Skill-call counts include failed attempts; the empty baseline can attempt to load nonexistent skills.",
                  "- These are repeated measurements on 400 patients, not 800 independent patients.",
                  "- Two inference seeds do not measure variation across independently learned libraries.",
                  f"- Training had {training_summary['rejected_updates']} rejected reflections out of {training_summary['training_cases']} cases; these are not intentional no-change decisions.",
                  "- Timing includes case execution and runner setup, but excludes model loading and post-run audits.",
                  "- Compare the serving configurations above before interpreting runtime: runs with different GPU or worker counts are not direct speed comparisons.",
                  "", "[Machine-readable scores and paths](comparison.json) · [Training chronology](training.md) · "
                  "[Prompts, tools, and traces](index.md)", ""])
    report = {"training_run": str(root), "split_sha256": training_manifest["split_sha256"],
              "evaluated_split_sha256": sorted(split_hashes),
              "training_hardware": {k: training_serving[k] for k in ("gpu_count", "replicas", "tensor_parallel_sizes")},
              "rows": rows}
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    (root / "comparison.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
