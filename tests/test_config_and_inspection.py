"""Exercise configuration, prompt provenance, and inspection of historical layouts."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from clinical_skill_loop.agent.settings import render_prompt
from clinical_skill_loop.experiments.config import load_config
from clinical_skill_loop.experiments.inspect import inspect_run, list_runs
from clinical_skill_loop.evaluation.provenance import relocate_source


class ConfigInspectionTests(unittest.TestCase):
    def test_followup_conditions_preserve_unrelated_budgets_and_prompts(self):
        root = Path(__file__).resolve().parents[1]
        baseline = load_config(root / 'configs/learning.toml')
        larger = load_config(root / 'configs/diagnosis-32k-probe.toml')
        expected = asdict(baseline.agent)
        expected['context_window'] = 32768
        self.assertEqual(asdict(larger.agent), expected)
        self.assertEqual(larger.prompt_template, baseline.prompt_template)
        self.assertEqual(larger.model_revision, baseline.model_revision)
        gold = load_config(root / 'configs/feedback-qwen38-64k.toml')
        binary = load_config(root / 'configs/feedback-qwen38-score-only-64k.toml')
        old_binary = load_config(root / 'configs/feedback-score-only-64k.toml')
        self.assertEqual(binary.agent, gold.agent)
        self.assertEqual(binary.model_revision, gold.model_revision)
        self.assertEqual(binary.prompt_template, old_binary.prompt_template)
        self.assertNotEqual(binary.prompt_template, gold.prompt_template)

    def test_config_relative_prompt_and_budgets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'prompt.md').write_text('Custom instructions: {{max_steps}} steps.')
            config = root / 'agent.toml'
            body = ('model_revision = "fixed"\nprompt = "prompt.md"\n[agent]\n'
                    'model = "synthetic"\nreasoning_effort = "none"\nmax_steps = 3\n')
            config.write_text(body)
            loaded = load_config(config)
            self.assertIsNone(loaded.agent.reasoning_effort)
            self.assertEqual(render_prompt(loaded.prompt_template, loaded.agent), 'Custom instructions: 3 steps.')
            for change in ['max_steps = 0', 'max_steps = true', 'max_steps = 1.5', 'typo_budget = 3']:
                config.write_text(body.replace('max_steps = 3', change))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    load_config(config)
            config.write_text(body)
            (root / 'prompt.md').write_text('   ')
            with self.assertRaisesRegex(ValueError, 'empty'):
                load_config(config)

    def test_inspection_uses_saved_prompt_tools_and_skills_without_patient_text(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'old-run'
            case = root / 'cases/0000'
            case.mkdir(parents=True)
            manifest = {'settings': {'model': 'synthetic'}, 'cases': [{'patient_id': 'HIDDEN_ID'}],
                        'model_revision': 'fixed', 'source_commit': 'fixed', 'skills': 'empty-frozen'}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            (case / 'patch.yml').write_text(json.dumps([
                {'id': 'system-prompt', 'config': {'personaPrefix': 'Saved historical prompt'}}]))
            events = [{'type': 'user/message', 'data': {'text': 'PRIVATE_HISTORY'}},
                      {'type': 'request/header', 'data': {'header': {'tools': [{'name': 'exam'}]}}}]
            (case / 'events.jsonl').write_text('\n'.join(map(json.dumps, events)))
            (case / 'skills-before').mkdir()
            (case / 'skills-before/manifest.json').write_text(json.dumps({'tree_sha256': 'empty', 'files': {}}))
            result = inspect_run(root)
            self.assertEqual(result['system_prompt'], 'Saved historical prompt')
            self.assertEqual(result['exposed_tools'], ['exam'])
            self.assertEqual(result['skills']['snapshots']['before']['files'], {})
            self.assertIsNone(result['skills']['snapshots']['after'])
            self.assertNotIn('HIDDEN_ID', json.dumps(result))
            self.assertNotIn('PRIVATE_HISTORY', json.dumps(result))
            self.assertEqual(list_runs(root.parent)[0]['scored_cases'], 0)
            with self.assertRaises(ValueError):
                inspect_run(root, -1)

    def test_historical_source_mapping_preserves_implementation_changes(self):
        original = b'from .data import CDMArchive\nVALUE = 1\n'
        moved = relocate_source('clinical.py', original)
        self.assertEqual(moved, b'from ..data.archive import CDMArchive\nVALUE = 1\n')
        self.assertNotEqual(moved, relocate_source('clinical.py', original.replace(b'1', b'2')))
