"""Validate a saved split against its archive and patient identities."""

from dataclasses import asdict
from .archive import CDMArchive, sha256_file


def validate_split(archive: CDMArchive, split: dict) -> None:
    if sha256_file(archive.path) != split["archive_sha256"]:
        raise ValueError("Archive checksum differs from the saved split")
    index = {c.admission_id: c for c in archive.index()}
    patient_groups = []
    for name in ("train", "holdout"):
        patients = set()
        admissions = set()
        for case in split[name]:
            if asdict(index[case["admission_id"]]) != case:
                raise ValueError("Split metadata differs from the archive index")
            if case["patient_id"] in patients or case["admission_id"] in admissions:
                raise ValueError("Repeated patient or admission within a split")
            patients.add(case["patient_id"])
            admissions.add(case["admission_id"])
        patient_groups.append(patients)
    if patient_groups[0] & patient_groups[1]:
        raise ValueError("Training and test sets share patients")
