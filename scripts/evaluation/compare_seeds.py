"""Summarize two audited stochastic replicates per model on fixed patients."""

if not __debug__:
    raise RuntimeError("Run without -O or PYTHONOPTIMIZE; validation requires assertions.")

import argparse
import json
from pathlib import Path

from clinical_skill_loop.evaluation.artifacts import read_run
from clinical_skill_loop.evaluation.provenance import frozen_source_hashes


def engine_seed(manifest):
    seeds = set()
    for server in manifest['serving']['servers']:
        argv = server['argv']
        seeds.add(int(argv[argv.index('--seed') + 1]) if '--seed' in argv else 0)
    assert len(seeds) == 1, 'Replica seeds differ'
    seed = seeds.pop()
    assert manifest['serving'].get('engine_seed', seed) == seed
    return seed


def deployment(manifest):
    configurations = []
    for server in manifest['serving']['servers']:
        argv = server['argv'].copy()
        if '--seed' in argv:
            index = argv.index('--seed')
            del argv[index:index + 2]
        configurations.append((server['gpu_ids'], server['cuda_home'], argv))
    return sorted(configurations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('originals', nargs='+', type=Path)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows, details, hardware, artifacts = [], [], [], []
    reference = None
    reference_prompt = None
    sessions = set()
    for original in args.originals:
        repeat = Path(f'{original}-seed{args.seed}')
        pair = [read_run(root) for root in (original, repeat)]
        first = pair[0][0]
        if reference is None:
            reference = first
        for root, (manifest, summary, timing), expected_seed in zip(
                (original, repeat), pair, (0, args.seed)):
            assert engine_seed(manifest) == expected_seed
            assert deployment(manifest) == deployment(first), f'{root}: deployment changed'
            patch = json.loads((root / 'cases/0000/patch.yml').read_text())
            prompt = [entry for entry in patch if entry.get('id') in {'system-prompt', 'agent-loop'}]
            if reference_prompt is None:
                reference_prompt = prompt
            assert prompt == reference_prompt, f'{root}: instructions changed'
            for key in ('settings', 'model_revision', 'endpoints', 'workers_per_endpoint'):
                assert manifest[key] == first[key], f'{root}: changed {key}'
            for key in ('cases', 'split_sha256', 'archive_sha256', 'metric', 'skills', 'feedback'):
                assert manifest[key] == reference[key], f'{root}: changed {key}'
            assert frozen_source_hashes(manifest) == frozen_source_hashes(reference)
            assert {k: v for k, v in manifest['settings'].items() if k not in {'model', 'reasoning_effort'}} == {
                k: v for k, v in reference['settings'].items() if k not in {'model', 'reasoning_effort'}}
            servers = manifest['serving']['servers']
            assert len(servers) == 6 and manifest['workers_per_endpoint'] == 4
            for server in servers:
                argv = server['argv']
                assert argv[argv.index('--tensor-parallel-size') + 1] == '1'
            for result_path in (root / 'cases').glob('*/result.json'):
                result = json.loads(result_path.read_text())
                session = result['session_id']
                assert session not in sessions, f'Reused session: {root}'
                sessions.add(session)
            failures = 400 - summary['statuses'].get('completed', 0)
            details.append(f"| {manifest['settings']['model']} | {expected_seed} | "
                           f"{summary['correct']}/400 | {summary['accuracy']:.2%} | "
                           f"{timing['wall_seconds']:.3f} | {failures} | "
                           f"{summary['tokens']['outputTokens']:,} |")
            artifacts.append(f'- `{root}`: complete traces, manifest, timing, scores, and independent audit.')
        accuracies = [entry[1]['accuracy'] for entry in pair]
        times = [entry[2]['wall_seconds'] for entry in pair]
        model = first['settings']['model']
        rows.append(f'| {model} | {accuracies[0]:.2%} | {accuracies[1]:.2%} | '
                    f'{sum(accuracies)/2:.2%} | {(max(accuracies)-min(accuracies))*100:.2f} | '
                    f'{times[0]/60:.2f} / {times[1]/60:.2f} | {sum(times)/120:.2f} |')
        thinking = 'Off (native)' if first['settings']['reasoning_effort'] is None else 'On (low requested)'
        precision = 'Official FP8' if model.endswith('-FP8') else 'BF16'
        hardware.append(f'| {model} | {precision} | {thinking} | 6 × A6000 (48 GB) | 1 | 6 | 4 / 24 |')
    assert len(sessions) == len(args.originals) * 800
    text = '''# Two-seed baseline comparison

Each model ran twice on the same 400 held-out patients, with engine seeds 0 and 1.
The data split remains seed 42. Every run passed the independent artifact audit;
all case sessions across these runs are distinct. Skills remained empty and frozen.

| Model | Seed 0 accuracy | Seed 1 accuracy | Mean accuracy | Range (percentage points) | Wall minutes, seed 0 / 1 | Mean wall minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
''' + '\n'.join(rows) + '''

| Model | Weight format | Thinking | Total GPUs per run | GPUs per replica (TP) | Independent replicas | Workers per replica / total |
| --- | --- | --- | --- | ---: | ---: | --- |
''' + '\n'.join(hardware) + '''

| Model | Engine seed | Correct | Accuracy | Wall seconds | Non-completions | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
''' + '\n'.join(details) + '''

Wall time includes data validation, model/tool sessions, and scoring; it excludes
model loading, compilation, warmup, and subsequent auditing. Timers use process
start and summary-write timestamps with approximately one second uncertainty.
All wall times measure six-GPU throughput. Each full model fits on one card;
the six replicas process different cases. These are not single-GPU runtimes.

The engine seed controls server-global random state; individual requests remain
unseeded, and online scheduling can affect outputs. Two runs provide descriptive
spread, not a reliable variance estimate or a guarantee of bitwise reproducibility.
The same 400 patients occur in both runs, so this is not an 800-patient test set.
Mean accuracy is the arithmetic mean of the two run accuracies.

FP8 on these Ampere GPUs uses fallback kernels. Thinking mode, tokenizers, and
output lengths also differ across models; speed differences cannot be attributed
to active parameter count alone. The frozen scorer evaluates primary diagnosis,
not treatment quality. All non-completions count as incorrect. No holdout results
were used to modify prompts, skills, sampling settings, or the scorer.
See [repeat protocol](seed_repeat_protocol.md) and [first-run comparison](model_comparison.md).

Local artifacts:

''' + '\n'.join(artifacts) + '\n'
    args.output.write_text(text)
    print(args.output)


if __name__ == '__main__':
    main()
