import json
import unittest

from clinical_skill_loop.evaluation.diagnosis import score_response


class EvaluationTests(unittest.TestCase):
    def test_single_diagnosis(self):
        value = json.dumps({"diagnosis": "Acute gallstone pancreatitis", "treatment": "Synthetic"})
        self.assertTrue(score_response(value, "pancreatitis")["correct"])
        self.assertFalse(score_response(value, "cholecystitis")["correct"])

    def test_no_credit_for_negation_or_differential(self):
        for diagnosis in ["No appendicitis", "Appendicitis or pancreatitis", "Appendicitis versus colitis"]:
            value = json.dumps({"diagnosis": diagnosis, "treatment": "Synthetic"})
            self.assertFalse(score_response(value, "appendicitis")["correct"])

    def test_only_final_diagnosis_counts(self):
        value = json.dumps({"diagnosis": "Colitis", "treatment": "Do not treat appendicitis"})
        self.assertFalse(score_response(value, "appendicitis")["correct"])
        for value in ["appendicitis", '{"diagnosis":"appendicitis"}', "[]", "null"]:
            self.assertFalse(score_response(value, "appendicitis")["valid_format"])

    def test_explanatory_prose_does_not_override_final_json(self):
        answer = json.dumps({"diagnosis": "Appendicitis", "treatment": "Synthetic"})
        value = "I considered pancreatitis.\n```json\n" + answer + "\n```"
        score = score_response(value, "appendicitis")
        self.assertTrue(score["correct"])
        self.assertFalse(score["strict_format"])
        self.assertFalse(score_response(answer + "\n" + answer, "appendicitis")["valid_format"])
        self.assertFalse(score_response(answer + " Actually, no.", "appendicitis")["valid_format"])
