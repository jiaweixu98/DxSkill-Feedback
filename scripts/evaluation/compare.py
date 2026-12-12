"""Compare audited runs on the same fixed holdout and frozen diagnosis metric."""

if not __debug__:
    raise RuntimeError("Run without -O or PYTHONOPTIMIZE; validation requires assertions.")

import argparse
import json
from pathlib import Path


from clinical_skill_loop.evaluation.artifacts import read_run
from clinical_skill_loop.evaluation.provenance import frozen_source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path, help='Reference run first')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    loaded = [read_run(p) for p in args.runs]
    reference, _, reference_time = loaded[0]
    prompt_configs = []
    for root in args.runs:
        patch = json.loads((root / 'cases/0000/patch.yml').read_text())
        prompt_configs.append([entry for entry in patch if entry.get('id') in {'system-prompt', 'agent-loop'}])
    assert all(config == prompt_configs[0] for config in prompt_configs), 'Clinical instructions differ'
    for manifest, _, _ in loaded[1:]:
        for key in ['cases', 'split_sha256', 'archive_sha256', 'metric', 'skills', 'feedback', 'workers_per_endpoint']:
            assert manifest[key] == reference[key], f'Comparison mismatch: {key}'
        assert len(manifest['endpoints']) == len(reference['endpoints']) == 6
        assert {k:v for k,v in manifest['settings'].items() if k not in {'model', 'reasoning_effort'}} == {
            k:v for k,v in reference['settings'].items() if k not in {'model', 'reasoning_effort'}}
        assert frozen_source_hashes(manifest) == frozen_source_hashes(reference)
    rows, cohorts, hardware = [], [], []
    for manifest, summary, timing in loaded:
        model = manifest['settings']['model']
        speedup = reference_time['wall_seconds'] / timing['wall_seconds']
        failures = 400 - summary['statuses'].get('completed', 0)
        servers = manifest['serving']['servers']
        tp = {int(s['argv'][s['argv'].index('--tensor-parallel-size')+1]) for s in servers}
        assert tp == {1} and len(servers) == 6
        workers = manifest["workers_per_endpoint"]
        hardware.append(f"| {model} | {manifest['settings']['reasoning_effort'] or 'none'} | "
                        f"{manifest['serving'].get('gpu_count', 'unrecorded')} | {len(servers)} | "
                        f"{workers} / {len(servers) * workers} |")
        rows.append(f"| {model} | {summary['correct']}/400 | {summary['accuracy']:.2%} | "
                    f"{timing['wall_seconds']/60:.2f} | {speedup:.2f}× | "
                    f"{summary['mean_case_seconds']:.1f} | {failures} | {summary['tokens']['outputTokens']:,} |")
        cohorts.append(f"| {model} | " + ' | '.join(
            f"{summary['by_class'][label]['accuracy']:.1%}" for label in loaded[0][1]['by_class']) + ' |')
    text = '''# Model comparison

Each run used the same 400 held-out cases, the same clinical instructions and
six replicas with tensor parallelism set to one. The scorer evaluates primary
diagnosis. Unfinished cases count as incorrect.

| Model | Reasoning effort | GPUs | Replicas | Workers per replica / total |
| --- | --- | ---: | ---: | ---: |
''' + '\n'.join(hardware) + '''

| Model | Correct | Accuracy | Wall minutes | Speedup vs first row | Mean case seconds | Non-completions | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
''' + '\n'.join(rows) + '''

| Model | ''' + ' | '.join(label.title() for label in loaded[0][1]['by_class']) + ''' |
| --- | ''' + ' ---: |' * len(loaded[0][1]['by_class']) + '''
''' + '\n'.join(cohorts) + '''

Speedup divides the first run's wall time by each run's wall time. Cases can
overlap across workers. Tokenization, reasoning and response length can all
affect these times.
'''
    args.output.write_text(text)
    print(args.output)


if __name__ == '__main__':
    main()
