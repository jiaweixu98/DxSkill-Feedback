"""Record the live local vLLM replicas and pinned model files before a run."""

if not __debug__:
    raise RuntimeError("Run without -O or PYTHONOPTIMIZE; validation requires assertions.")

import argparse
import importlib.metadata
import json
import subprocess
from pathlib import Path
from urllib.request import urlopen

from clinical_skill_loop.data.archive import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--validation", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--engine-seed", type=int, default=0)
    parser.add_argument("--gpu-ids", nargs="+", default=list("012345"),
                        help="Expected physical GPU sets, one per replica (e.g. 0 1 or 0,1)")
    args = parser.parse_args()
    model_manifest = json.loads(args.model_manifest.read_text())
    servers = []
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            argv = (proc / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
            if '--served-model-name' not in argv or argv[argv.index('--served-model-name')+1] != args.model:
                continue
            if len(argv) < 3 or not argv[1].endswith('/vllm') or argv[2] != 'serve':
                continue
            env = dict(item.split('=', 1) for item in
                       (proc / 'environ').read_bytes().decode().split('\0') if '=' in item)
            # Other experiments can serve the same model on disjoint GPUs.
            if env.get('CUDA_VISIBLE_DEVICES') not in args.gpu_ids:
                continue
            assert argv[argv.index('--revision')+1] == model_manifest['revision']
            actual_seed = int(argv[argv.index('--seed')+1]) if '--seed' in argv else 0
            assert actual_seed == args.engine_seed
            port = argv[argv.index('--port')+1]
            with urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=10) as response:
                assert args.model in {row['id'] for row in json.load(response)['data']}
            servers.append({'pid': int(proc.name), 'argv': argv,
                            'gpu_ids': env['CUDA_VISIBLE_DEVICES'], 'cuda_home': env.get('CUDA_HOME'),
                            'environment': {k: env[k] for k in ('OMP_NUM_THREADS', 'VLLM_WORKER_MULTIPROC_METHOD',
                                'VLLM_CACHE_ROOT', 'TRITON_CACHE_DIR', 'TOKENIZERS_PARALLELISM') if k in env}})
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    assert len(servers) == len(args.gpu_ids) and {s['gpu_ids'] for s in servers} == set(args.gpu_ids)
    manifest = {
        'replicas': len(servers),
        'gpu_count': len({gpu for s in servers for gpu in s['gpu_ids'].split(',')}),
        'tensor_parallel_sizes': [int(s['argv'][s['argv'].index('--tensor-parallel-size') + 1]) for s in servers],
        'servers': sorted(servers, key=lambda s: s['gpu_ids']),
        'packages': {name: importlib.metadata.version(name) for name in
                     ['vllm', 'torch', 'transformers', 'flashinfer-python']},
        'driver': subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                           '--format=csv,noheader'], text=True).splitlines()[0],
        'model_manifest': model_manifest,
        'engine_seed': args.engine_seed,
        'generation_defaults': {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20,
                                'enable_thinking': not args.no_thinking,
                                'reasoning_effort': None if args.no_thinking else 'low'},
        'validation': {str(p): sha256_file(p) for p in args.validation},
        'serving_lock_sha256': sha256_file(Path('requirements/serving.lock.txt')),
        'harness_lock_sha256': sha256_file(Path('requirements/harness.lock.txt')),
        'launcher_sha256': sha256_file(Path('scripts/serving/launch.sh')),
    }
    with args.output.open('x') as stream:
        stream.write(json.dumps(manifest, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
