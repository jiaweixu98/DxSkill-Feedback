import json
import unittest

from clinical_skill_loop.agent.tools import ClinicalTools, Observations


def synthetic_case(marker="CASE_A"):
    catalog = [{"itemid": "51301", "label": "White Blood Cells", "fluid": "Blood",
                "corresponding_ids": "[51301, 51755]"},
               {"itemid": "50956", "label": "Lipase", "fluid": "Blood", "corresponding_ids": "[]"}]
    lab = [{"itemid": "51755", "valuestr": "12", "ref_range_lower": "4", "ref_range_upper": "11"}]
    images = [{"region": "Abdomen", "modality": "CT", "exam_name": "CT abdomen",
               "text": marker + " synthetic first report"},
              {"region": "Abdomen", "modality": "CT", "exam_name": "CT abdomen",
               "text": marker + " synthetic second report"}]
    return Observations(marker + " synthetic history", marker + " synthetic exam", lab, images, catalog)


class ClinicalTests(unittest.TestCase):
    def test_physical_and_patient_isolation(self):
        a, b = ClinicalTools(synthetic_case()), ClinicalTools(synthetic_case("CASE_B"))
        self.assertIn("CASE_A", a.physical_examination())
        self.assertNotIn("CASE_A", json.dumps(b.case.to_dict()))

    def test_panel_synonym_and_missing_test(self):
        tools = ClinicalTools(synthetic_case())
        for name in ["CBC", "Complete Blood Count", "WBC", "White Blood Cells"]:
            result = tools.laboratory_tests([name])["tests"][0]
            self.assertEqual(result["results"][0]["value"], "12")
        self.assertIn("status", tools.laboratory_tests(["Lipase"])["tests"][0])
        self.assertIn("status", tools.laboratory_tests(["invented-test"])["tests"][0])

    def test_imaging_order_and_reset(self):
        a, b = ClinicalTools(synthetic_case()), ClinicalTools(synthetic_case())
        self.assertIn("first", a.imaging("abdomen and pelvis", "CT")["text"])
        self.assertIn("second", a.imaging("Abdomen", "computed tomography")["text"])
        self.assertIn("status", a.imaging("Abdomen", "CT"))
        self.assertIn("first", b.imaging("Abdomen", "CT")["text"])
        self.assertIn("status", b.imaging("Chest", "CT"))


if __name__ == "__main__":
    unittest.main()
