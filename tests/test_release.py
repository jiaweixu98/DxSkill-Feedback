"""Check the public checkout with synthetic data and synthetic file paths."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from clinical_skill_loop.data.archive import sha256_file
from clinical_skill_loop.evaluation.diagnosis import summarize
from scripts.evaluation.report import render_report


class ReleaseTests(unittest.TestCase):
    def test_generated_material_stays_out_of_git(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            shutil.copyfile(Path(__file__).resolve().parents[1] / ".gitignore", repo / ".gitignore")
            private = {
                ".env.local", "private/qwen/serving.json", "splits/holdout.json",
                "runs/experiment/training.md", "custom/steps/0001/solve/patch.yml",
                "custom/cases/0001/events.jsonl", "custom/trace.md", "custom/input.md",
                "custom/skills.diff", "custom/library/learned/SKILL.md", "custom/.runtime/home/note",
                "local_data/cases.pkl", "custom/notes.tsv", "archive.zip", "weights.safetensors",
            }
            public = {
                "src/clinical_skill_loop/resources/tool_mappings.json",
                "src/clinical_skill_loop/data/archive.py", "CITATION.cff", "LICENSE",
                "baselines/dxevolve/native-adapter.patch", "configs/learning.toml",
            }
            result = subprocess.run(
                ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "--stdin"],
                input="\n".join(sorted(private | public)) + "\n",
                cwd=repo, text=True, capture_output=True, check=True,
            )
            self.assertEqual(set(result.stdout.splitlines()), private)

    def test_report_uses_recorded_settings_and_omits_private_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = {
                "settings": {"model": "synthetic", "context_window": 32768, "max_tokens": 8192},
                "serving": {"gpu_count": 2, "engine_seed": 7}, "endpoints": ["local"],
                "workers_per_endpoint": 3, "skills": "frozen-library", "partition": "holdout",
                "skill_manifest": {"tree_sha256": "synthetic-tree"},
                "model_revision": "revision", "source_commit": "commit",
                "cases": [{"patient_id": "PRIVATE_SENTINEL"}],
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            digest = sha256_file(root / "manifest.json")
            row = {
                "status": "completed", "expected_label": "appendicitis",
                "score": {"correct": True, "valid_format": True, "strict_format": True},
                "usage": {"inputTokens": 2, "outputTokens": 1, "totalTokens": 3},
                "steps": 2, "elapsed_seconds": 0.2, "tool_calls": {"PRIVATE_SENTINEL": 1},
                "skill_hash_before": "unchanged", "skill_hash_after": "unchanged",
            }
            summary = {**summarize([row] * 400), "manifest_sha256": digest}
            (root / "summary.json").write_text(json.dumps(summary))
            (root / "audit.json").write_text(json.dumps({
                "manifest_sha256": digest, "verified_cases": 400, "unique_sessions": 400,
                "cases_using_each_tool": {},
            }))
            (root / "timing.json").write_text(json.dumps({
                "status": "completed", "wall_seconds": 23.5, "started_unix": 1, "finished_unix": 24.5,
                "summary_sha256": sha256_file(root / "summary.json"),
            }))
            report = render_report(root)
            for field in ("Partition — test", "400/400", "synthetic-tree", "32,768", "8,192", "3 per replica", "23.5 seconds"):
                self.assertIn(field, report)
            for field in ("holdout", "PRIVATE_SENTINEL", str(root), "A6000", "empty-frozen"):
                self.assertNotIn(field, report)
