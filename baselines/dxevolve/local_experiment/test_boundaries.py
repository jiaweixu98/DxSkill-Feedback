"""Integration checks for the fixed-split adapter's critical data boundaries."""
import os, sys, json, pickle, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES']=''
from local_experiment.run_fixed import FrozenStore, TAGS, CLINICAL_FIELDS
from langchain_community.embeddings import FakeEmbeddings
from agents.agent import create_prompt
from evaluate_cdm import get_feedback

class Boundaries(unittest.TestCase):
    def test_frozen_store_rejects_all_publication(self):
        store=FrozenStore(embeddings=FakeEmbeddings(size=8))
        with self.assertRaises(RuntimeError):store.add_experience({'summary':'forbidden'})
        with self.assertRaises(RuntimeError):store.save()
    def test_prompt_advertises_only_enabled_search(self):
        prompt=create_prompt(TAGS,['Physical Examination','Laboratory Tests','Imaging','Experience Search'],'','')
        text=prompt.format(input='Synthetic history',agent_scratchpad='')
        self.assertIn('You MUST use Experience Search',text)
        self.assertNotIn('Guideline Search',text)
        self.assertNotIn('PubMed Search',text)
    def test_patient_and_partition_boundary(self):
        split=json.loads((ROOT/'local_data/split.json').read_text())
        self.assertEqual(len(split['train']),250);self.assertEqual(len(split['holdout']),400)
        self.assertFalse({r['patient_id'] for r in split['train']} & {r['patient_id'] for r in split['holdout']})
        self.assertFalse(set(CLINICAL_FIELDS)&{'pathology','Discharge Diagnosis','ICD Diagnosis','Procedures Discharge'})

if __name__=='__main__': unittest.main()
