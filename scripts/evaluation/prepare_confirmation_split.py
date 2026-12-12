"""Freeze a test set matching the preliminary evaluation set’s disease counts."""
import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from clinical_skill_loop.data.archive import CDMArchive, sha256_file
from clinical_skill_loop.data.validation import validate_split


def make_confirmation_split(cases, parent, seed, parent_sha256):
    """Use index metadata only; exclude patients from both parent partitions."""
    if len({case.admission_id for case in cases}) != len(cases):
        raise ValueError('Admission IDs must be unique')
    index = {case.admission_id: asdict(case) for case in cases}
    used = set()
    for partition in ('train', 'holdout'):
        for row in parent[partition]:
            if index.get(row['admission_id']) != row:
                raise ValueError('Parent metadata differs from the archive index')
            if row['patient_id'] in used:
                raise ValueError('Parent repeats a patient within or across partitions')
            used.add(row['patient_id'])
    targets = Counter(row['pathology'] for row in parent['holdout'])
    if not targets:
        raise ValueError('Preliminary evaluation set must not be empty')
    groups = defaultdict(list)
    for case in sorted(cases, key=lambda row: row.admission_id):
        if not case.patient_id:
            raise ValueError('Patient IDs are required')
        if case.patient_id not in used:
            groups[case.patient_id].append(case)
    rng = random.Random(seed)
    # Choose a patient representative BEFORE stratification, including patients
    # with admissions from different cohorts. This prevents cross-class overlap.
    by_class = defaultdict(list)
    for patient in sorted(groups):
        representative = rng.choice(groups[patient])
        by_class[representative.pathology].append(representative)
    selected = []
    for label, count in sorted(targets.items()):
        if len(by_class[label]) < count:
            raise ValueError(f'Insufficient eligible patients for {label}')
        selected.extend(rng.sample(by_class[label], count))
    rng.shuffle(selected)
    return {
        'schema_version': 1,
        'archive_sha256': parent['archive_sha256'],
        'seed': seed,
        'strategy': 'frozen-parent-training; new-patients-matched-holdout-class-counts',
        'train': [dict(row) for row in parent['train']],
        'holdout': [asdict(row) for row in selected],
        'excluded_repeat_admissions': len(cases) - len({row.patient_id for row in cases}),
        'unused_patient_count': len({row.patient_id for row in cases}) - len(parent['train']) - len(selected),
        'confirmation': {
            'parent_split_sha256': parent_sha256,
            'excluded_parent_holdout_patients': len(parent['holdout']),
            'eligible_patients_before_selection': len(groups),
            'eligible_patients_after_selection': len(groups) - len(selected),
            'class_counts': dict(sorted(targets.items())),
            'selection': 'One seeded random admission per eligible patient, then seeded within-class sampling and final shuffle; no clinical text, predictions, or scores used.',
        },
    }


def validate_confirmation(split, parent):
    if split['train'] != parent['train']:
        raise ValueError('Training membership or order changed')
    prior = {row['patient_id'] for name in ('train', 'holdout') for row in parent[name]}
    patients = [row['patient_id'] for row in split['holdout']]
    if len(patients) != len(set(patients)) or prior.intersection(patients):
        raise ValueError('Confirmation patients repeat or overlap the parent')
    if Counter(row['pathology'] for row in split['holdout']) != Counter(row['pathology'] for row in parent['holdout']):
        raise ValueError('Confirmation class counts differ')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20260924)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    archive = CDMArchive(args.archive)
    parent = json.loads(args.parent.read_text())
    validate_split(archive, parent)
    split = make_confirmation_split(archive.index(), parent, args.seed, sha256_file(args.parent))
    validate_split(archive, split)
    validate_confirmation(split, parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(split, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'holdout_patients': len(split['holdout']), 'split_sha256': sha256_file(args.output), **split['confirmation']}, indent=2))


if __name__ == '__main__':
    main()
