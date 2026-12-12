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
    for root, (manifest, summary, timing) in zip(args.runs, loaded):
        model = manifest['settings']['model']
        speedup = reference_time['wall_seconds'] / timing['wall_seconds']
        failures = 400 - summary['statuses'].get('completed', 0)
        servers = manifest['serving']['servers']
        tp = {int(s['argv'][s['argv'].index('--tensor-parallel-size')+1]) for s in servers}
        assert tp == {1} and len(servers) == 6
        thinking = 'Off (native)' if manifest['settings']['reasoning_effort'] is None else 'On (low requested)'
        precision = 'Official FP8' if model.endswith('-FP8') else 'BF16'
        hardware.append(f"| {model} | {precision} | {thinking} | 6 × A6000, 48 GB each | 1 (TP=1) | 6 | 4 / 24 |")
        rows.append(f"| {model} | {summary['correct']}/400 | {summary['accuracy']:.2%} | "
                    f"{timing['wall_seconds']/60:.2f} | {speedup:.2f}× | "
                    f"{summary['mean_case_seconds']:.1f} | {failures} | {summary['tokens']['outputTokens']:,} |")
        cohorts.append(f"| {model} | " + ' | '.join(
            f"{summary['by_class'][label]['accuracy']:.1%}" for label in loaded[0][1]['by_class']) + ' |')
    text = '''# Model baseline comparison

Each model attempted the same 400 held-out cases once through DeepSeek Harness,
using six A6000 GPUs, 24 concurrent workers, fresh sessions, identical clinical
tools and prompts, and empty frozen skills. All runs passed the independent
artifact audit. Non-completions remain incorrect in the 400-case denominator.

| Model | Weight format | Thinking | Total GPUs per run | GPUs per replica | Independent replicas | Workers per replica / total |
| --- | --- | --- | --- | --- | ---: | --- |
''' + '\n'.join(hardware) + '''

| Model | Correct | Accuracy | Wall minutes | Speedup vs 27B | Mean case seconds | Non-completions | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
''' + '\n'.join(rows) + '''

| Model | Appendicitis | Cholecystitis | Diverticulitis | Pancreatitis |
| --- | ---: | ---: | ---: | ---: |
''' + '\n'.join(cohorts) + '''

Wall time includes data validation, all model/tool sessions, and automatic
scoring. It excludes downloading, server startup/compilation, and subsequent
auditing. Mean case latency overlaps across workers. The timer uses OS process
start and summary-file write timestamps, with about one second uncertainty.
Each replica holds the entire model on one GPU; the six GPUs process separate
cases. No model is sharded across multiple GPUs. These full-run wall times are
six-GPU throughput measurements, not single-GPU runtimes. Mean case latency is
also measured under four-worker contention, not as an isolated single request.

Weight format and thinking mode are listed explicitly for each model. FP8
deployment on Ampere uses compatible fallback kernels rather than native FP8
Tensor Core operations. Different tokenizers, thinking behavior, and
trajectory lengths affect runtime. These are practical deployment speedups,
not isolated kernel benchmarks. This is one stochastic run per model.
Non-thinking models can gain speed by generating fewer tokens, so their speedup
must not be attributed to architecture or active parameter count alone.

The frozen scorer evaluates one primary diagnosis in the final JSON; treatment
quality is not scored. Its conservative negation rule and output-format policy
remain unchanged. See [comparison protocol](small_model_protocol.md) and
[original scoring protocol](baseline_protocol.md) for details. These holdout
results must not become feedback for skill learning.
The additional MoE condition is specified in [MoE protocol](moe_protocol.md).

Local artifacts:

''' + '\n'.join(f'- `{root}`: manifest, timing, scores, audit, and complete traces.' for root in args.runs) + '\n'
    args.output.write_text(text)
    print(args.output)


if __name__ == '__main__':
    main()
