"""Inspect MIMIC-CDM in place; keep clinical text out of reports and split manifests."""

import csv
import hashlib
import io
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile


@dataclass(frozen=True)
class CaseIndex:
    admission_id: str
    patient_id: str
    pathology: str


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CDMArchive:
    """Read the supplied ZIP without extraction or pickle deserialization."""

    def __init__(self, path: Path):
        self.path = path

    @staticmethod
    def _member(archive: ZipFile, name: str) -> str:
        matches = [n for n in archive.namelist() if Path(n).name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one archive member named {name}")
        return matches[0]

    def rows(self, name: str) -> list[dict[str, str]]:
        with ZipFile(self.path) as archive:
            with archive.open(self._member(archive, name)) as raw:
                return list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8")))

    def index(self) -> list[CaseIndex]:
        with ZipFile(self.path) as archive:
            labels = json.loads(archive.read(self._member(archive, "pathology_ids.json")))
        pathologies = {}
        for label, admissions in labels.items():
            for admission in admissions:
                admission = str(admission)
                if admission in pathologies:
                    raise ValueError("Repeated admission in pathology index")
                pathologies[admission] = label

        patients = {}
        for row in self.rows("radiology_reports.csv"):
            # Official MIMIC-IV-Note format: subject_id-note_type-note_seq.
            match = re.fullmatch(r"(\d+)-(RR|AR)-(\d+)", row["note_id"])
            if not match:
                raise ValueError("Unrecognized radiology note ID; cannot establish patient groups")
            admission, patient = row["hadm_id"], match[1]
            if admission in patients and patients[admission] != patient:
                raise ValueError("Conflicting patient IDs for one admission")
            patients[admission] = patient
        histories = [row["hadm_id"] for row in self.rows("history_of_present_illness.csv")]
        if len(histories) != len(set(histories)):
            raise ValueError("Repeated admission in history table")
        if set(histories) != set(pathologies) or set(histories) != set(patients):
            raise ValueError("History, pathology, and patient mapping coverage differ")
        return [CaseIndex(a, patients[a], pathologies[a]) for a in sorted(histories)]

    def audit(self) -> dict:
        index = self.index()
        tables = {}
        with ZipFile(self.path) as archive:
            names = sorted(Path(n).name for n in archive.namelist() if n.endswith(".csv"))
            checksums = archive.read(self._member(archive, "SHA256SUMS.txt")).decode()
            verified = 0
            for line in checksums.splitlines():
                if not line.strip():
                    continue
                expected, name = line.split(maxsplit=1)
                member = self._member(archive, Path(name.lstrip("*")).name)
                with archive.open(member) as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != expected:
                    raise ValueError(f"Checksum mismatch: {Path(member).name}")
                verified += 1
        for name in names:
            rows = self.rows(name)
            tables[name] = {"rows": len(rows), "columns": list(rows[0]) if rows else []}
        return {
            "archive_sha256": sha256_file(self.path),
            "verified_member_checksums": verified,
            "cases": len(index),
            "patients": len({case.patient_id for case in index}),
            "pathologies": dict(sorted(Counter(c.pathology for c in index).items())),
            "patient_mapping_source": "MIMIC-IV-Note radiology note_id subject_id prefix",
            "tables": tables,
        }
