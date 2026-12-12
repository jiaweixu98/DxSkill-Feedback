"""Case-local observation tools, following the MIMIC-CDM interactive protocol."""

import ast
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from importlib.resources import files

from ..data.archive import CDMArchive


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


@dataclass
class Observations:
    history: str
    physical_examination: str
    laboratory: list[dict]
    radiology: list[dict]
    lab_catalog: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)


class ObservationRepository:
    """Loads observation tables only. Diagnosis and discharge tables are never read."""

    def __init__(self, archive: CDMArchive):
        self.history = {r["hadm_id"]: r["hpi"] for r in archive.rows("history_of_present_illness.csv")}
        self.physical = {r["hadm_id"]: r["pe"] for r in archive.rows("physical_examination.csv")}
        self.laboratory = defaultdict(list)
        self.radiology = defaultdict(list)
        for row in archive.rows("laboratory_tests.csv"):
            self.laboratory[row["hadm_id"]].append({k: v for k, v in row.items() if k != "hadm_id"})
        for row in archive.rows("radiology_reports.csv"):
            self.radiology[row["hadm_id"]].append(
                {k: v for k, v in row.items() if k not in {"hadm_id", "note_id"}})
        self.catalog = archive.rows("lab_test_mapping.csv")

    def get(self, admission: str) -> Observations:
        return Observations(self.history[admission], self.physical.get(admission, "Not available."),
                            self.laboratory[admission], self.radiology[admission], self.catalog)


class ClinicalTools:
    """No filesystem, patient lookup, hidden answers, or historical state in tool inputs."""

    def __init__(self, observations: Observations):
        self.case = observations
        self.scan_counts = defaultdict(int)
        self.calls = []
        self.mappings = json.loads(files("clinical_skill_loop").joinpath(
            "resources/tool_mappings.json").read_text())
        self.names = defaultdict(set)
        self.labels = {}
        for row in observations.lab_catalog:
            item = str(row["itemid"])
            if item:
                self.labels[item] = row
            related = {str(x) for x in ast.literal_eval(row["corresponding_ids"])}
            if item:
                related.add(item)
            self.names[normalize(row["label"])].update(related)
            self.names[normalize(re.sub(r"\s*\([^)]*\)", "", row["label"]))].update(related)
            for short in re.findall(r"\(([^)]+)\)", row["label"]):
                self.names[normalize(short)].update(related)
        for panel, ids in self.mappings["ADDITIONAL_LAB_TEST_MAPPING"].items():
            aliases = [panel, re.sub(r"\s*\([^)]*\)", "", panel)]
            aliases += re.findall(r"\(([^)]+)\)", panel)
            for alias in aliases:
                self.names[normalize(alias)].update(str(i) for i in ids)
        for alias, panel in self.mappings["ADDITIONAL_LAB_TEST_MAPPING_SYNONYMS"].items():
            self.names[normalize(alias)].update(self.names[normalize(panel)])
            long_name = normalize(re.sub(r"\s*\([^)]*\)", "", alias))
            self.names[long_name].update(self.names[normalize(panel)])
            if long_name.endswith("test"):
                self.names[long_name + "s"].update(self.names[normalize(panel)])
            for short in re.findall(r"\(([^)]+)\)", alias):
                self.names[normalize(short)].update(self.names[normalize(panel)])
        # Common abbreviations not consistently present in the released catalog.
        for alias, label in {"wbc": "White Blood Cells", "crp": "C-Reactive Protein",
                             "bun": "Urea Nitrogen", "lfts": "Liver Function Panel (LFP)",
                             "pt": "PT", "inr": "INR(PT)", "ua": "Urinalysis"}.items():
            self.names[alias].update(self.names[normalize(label)])

    def physical_examination(self) -> str:
        self.calls.append({"tool": "physical_examination", "arguments": {}})
        return self.case.physical_examination

    def laboratory_tests(self, tests: list[str]) -> dict:
        self.calls.append({"tool": "laboratory_tests", "arguments": {"tests": tests}})
        results = []
        for test in tests:
            key = normalize(test)
            ids = self.names.get(key, set())
            if key.isdigit():
                ids = {key}
            matches = []
            for row in self.case.laboratory:
                if row["itemid"] in ids:
                    meta = self.labels.get(row["itemid"], {})
                    matches.append({"test": meta.get("label", row["itemid"]),
                                    "fluid": meta.get("fluid", ""), "value": row["valuestr"],
                                    "reference_lower": row["ref_range_lower"],
                                    "reference_upper": row["ref_range_upper"]})
            if matches:
                results.append({"requested": test, "results": matches})
            else:
                # Generic catalog suggestions reveal no case-specific availability.
                suggestions = sorted(n for n in self.names if key and (key in n or n in key))[:8]
                results.append({"requested": test, "status": "Not available or name not recognized.",
                                "catalog_suggestions": suggestions})
        return {"tests": results}

    def imaging(self, region: str, modality: str) -> dict:
        self.calls.append({"tool": "imaging", "arguments": {"region": region, "modality": modality}})
        r = normalize(region)
        if any(x in r for x in ["abdom", "pelvi", "ruq", "right upper", "gallbladder"]):
            r = "abdomen"
        m = normalize(modality)
        m = {"us": "ultrasound", "ultrasonography": "ultrasound", "x ray": "radiograph",
             "xray": "radiograph", "computed tomography": "ct",
             "magnetic resonance imaging": "mri"}.get(m, m)
        matches = [x for x in self.case.radiology if normalize(x["region"]) == r
                   and m in {normalize(x["modality"]), normalize(
                       self.mappings["UNIQUE_TO_BROAD_MODALITY"].get(x["modality"], ""))}]
        key = (r, m)
        index = self.scan_counts[key]
        if index >= len(matches):
            return {"status": "No further report available for this region and modality."}
        self.scan_counts[key] += 1
        return matches[index]
