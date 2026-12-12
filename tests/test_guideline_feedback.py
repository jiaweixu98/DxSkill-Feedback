"""Guideline supervision is label-specific and restricted to completed training cases."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from clinical_skill_loop.learning.feedback import FeedbackReader, visible_prediction
from clinical_skill_loop.learning.guidelines import guideline_for


class GuidelineFeedbackTests(unittest.TestCase):
    def test_excerpts_match_original_experiment_and_are_not_modified(self):
        hashes = {
            'appendicitis': 'bb083dfee86295099e3ac1a9162dd5eda03cac7361b7c751efacd4abbe63bf3b',
            'cholecystitis': 'ebc498696c0fe9aa53dd202bb312a87c3cba12fefc26e3b57809a175eed4bb72',
            'diverticulitis': 'a2cd1f79dc836c439a561bfd7c38e8bdea97dd6e3d8642247e11ce02db560383',
            'pancreatitis': '5c088505ef6399922248e37fa956f4e7bb34dd0c785fdff954309e0665b0f2ed',
        }
        for label, digest in hashes.items():
            with self.subTest(label=label):
                record = {'expected_label': label, 'score': {'correct': False}, 'final_response': 'Own answer'}
                visible = visible_prediction(record, 'score-gold-guideline-trajectory')
                self.assertEqual(hashlib.sha256(visible['clinical_guideline'].encode()).hexdigest(), digest)
                self.assertNotIn('clinical_guideline', record)
                for mode in ('score-gold-trajectory', 'score-only-trajectory', 'trajectory-only'):
                    self.assertNotIn('clinical_guideline', visible_prediction(record, mode))
        for label in ('unknown', '../appendicitis', ''):
            with self.assertRaises(ValueError):
                guideline_for(label)

    def test_pagination_and_history_use_each_completed_cases_own_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); cases = []
            labels = ['appendicitis', 'pancreatitis']
            for i, label in enumerate(labels):
                p = root / str(i); p.mkdir(); cases.append(str(p))
                (p/'prediction.json').write_text(json.dumps({'expected_label': label, 'score': {'correct': False}}))
                (p/'trajectory.json').write_text('observations ' * 1000)
            reader = FeedbackReader({'cases': cases, 'feedback_mode': 'score-gold-guideline-trajectory',
                                     'skill_interface': 'native-v1'}, root/'access.jsonl')
            self.assertEqual([x['expected_label'] for x in reader.list_history()], labels)
            for i, label in enumerate(labels):
                offset = 0; text = ''
                while offset is not None:
                    page = reader.read_case(i, offset)
                    self.assertEqual(page['prediction']['clinical_guideline'], guideline_for(label))
                    text += page['trajectory']; offset = page['next_offset']
                self.assertEqual(text, 'observations ' * 1000)
            with self.assertRaises(ValueError):
                reader.read_case(2)
