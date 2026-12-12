"""Sequentially repeat frozen model conditions using a new vLLM engine seed."""

if not __debug__:
    raise RuntimeError("Run without -O or PYTHONOPTIMIZE; validation requires assertions.")

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from clinical_skill_loop.data.archive import sha256_file


ROOT = Path(__file__).resolve().parents[2]


def server_command(server, seed, model, serving_python, vllm_bin, model_root):
    """Preserve recorded inference flags while replacing host-specific paths."""
    argv = server['argv'].copy()
    if len(argv) < 4 or argv[2] != 'serve':
        raise ValueError('Expected a recorded Python/vLLM serve command')
    argv[:4] = [str(serving_python), str(vllm_bin), 'serve',
                str(model_root / model.rsplit('/', 1)[-1])]
    if '--seed' in argv:
        argv[argv.index('--seed') + 1] = str(seed)
    else:
        argv += ['--seed', str(seed)]
    return argv


def verify_model_files(model_root, model, manifest):
    directory = model_root / model.rsplit('/', 1)[-1]
    for name, expected in manifest['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Invalid recorded model file path: {name}')
        if sha256_file(directory / relative) != expected:
            raise ValueError(f'Model file checksum differs: {name}')


def wait_ready(processes, model):
    deadline = time.monotonic() + 900
    pending = set(range(6))
    while pending:
        for gpu in list(pending):
            if processes[gpu].poll() is not None:
                raise RuntimeError(f'Replica {gpu} exited during startup')
            try:
                with urlopen(f'http://127.0.0.1:{8000+gpu}/v1/models', timeout=2) as response:
                    ids = {row['id'] for row in json.load(response)['data']}
                if model in ids:
                    pending.remove(gpu)
            except OSError:
                pass
        if time.monotonic() > deadline:
            raise TimeoutError(f'Replicas not ready: {pending}')
        if pending:
            time.sleep(2)


def stop_servers(processes):
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f'Replica {process.pid} did not shut down; inspect it before continuing')


def run_condition(original, options):
    seed, archive = options.seed, options.archive
    previous = json.loads((original / 'manifest.json').read_text())
    run = Path(str(original) + f'-seed{seed}')
    output = run / 'logs'
    # Refuse reuse of partial runs; each attempt must stay reviewable.
    run.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    model = previous['settings']['model']
    # Preserve the original agent settings and actual prompt, not today's defaults.
    patch = json.loads((original / 'cases/0000/patch.yml').read_text())
    prompt = next(e['config']['personaPrefix'] for e in patch if e.get('id') == 'system-prompt')
    (output / 'prompt.md').write_text(prompt, encoding='utf-8')
    config_path = output / 'agent.toml'
    values = previous['settings']
    lines = ['model_revision = ' + json.dumps(previous['model_revision']),
             'prompt = "prompt.md"', '', '[agent]']
    for name, value in values.items():
        lines.append(name + ' = ' + json.dumps('none' if value is None else value))
    config_path.write_text('\n'.join(lines) + '\n')
    processes, streams = [], []
    environment = dict(os.environ)
    environment['PATH'] = str(options.vllm_bin.parent) + ':' + environment['PATH']
    if options.cuda_home is not None:
        environment['CUDA_HOME'] = str(options.cuda_home)
    environment.pop('VLLM_BIN', None)
    environment['PYTHONPATH'] = str(ROOT / 'src')
    print(json.dumps({'model': model, 'phase': 'starting', 'seed': seed, 'run': str(run)}), flush=True)
    try:
        servers = sorted(previous['serving']['servers'], key=lambda s: s['gpu_ids'])
        assert [s['gpu_ids'] for s in servers] == list('012345')
        for gpu, server in enumerate(servers):
            argv = server_command(server, seed, model, options.serving_python,
                                  options.vllm_bin, options.model_root)
            assert argv[argv.index('--port')+1] == str(8000+gpu)
            env = {**environment, 'CUDA_VISIBLE_DEVICES': str(gpu)}
            stream = (output / f'gpu{gpu}.log').open('w')
            streams.append(stream)
            processes.append(subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT))
        wait_ready(processes, model)

        def warm(gpu):
            target = output / f'stability-gpu{gpu}.json'
            result = subprocess.run([str(options.harness_python), 'scripts/serving/check.py', '--model', model,
                                     '--endpoint', f'http://127.0.0.1:{8000+gpu}/v1',
                                     '--requests', '8', '--output', str(target)], capture_output=True, text=True)
            if not target.exists():
                raise RuntimeError(result.stderr)
            report = json.loads(target.read_text())
            assert report['total'] == 8
            assert all('error' not in row and 'usage' in row for row in report['requests']), report
            # The known repeated-word MoE output weakness is recorded, not hidden.
            if report['passed'] != 8 and 'Qwen3-30B-A3B-Instruct' not in model:
                raise RuntimeError(f'Synthetic output check failed on GPU {gpu}: {report["passed"]}/8')
            return target

        with ThreadPoolExecutor(max_workers=6) as pool:
            validations = list(pool.map(warm, range(6)))
        model_manifest = output / 'model-manifest.json'
        model_manifest.write_text(json.dumps(previous['serving']['model_manifest'], indent=2) + '\n')
        serving_manifest = output / 'serving-manifest.json'
        record = [str(options.serving_python), 'scripts/serving/record.py', '--model', model,
                  '--model-manifest', str(model_manifest), '--engine-seed', str(seed),
                  '--validation', *map(str, validations), '--output', str(serving_manifest)]
        if previous['settings']['reasoning_effort'] is None:
            record.append('--no-thinking')
        subprocess.run(record, env=environment, check=True, capture_output=True, text=True)
        command = [str(options.harness_python), '-m', 'clinical_skill_loop.experiments.baseline', str(archive),
                   '--config', str(config_path), '--partition', 'holdout', '--split', str(options.split), '--model', model,
                   '--model-revision', previous['model_revision'],
                   '--reasoning-effort', previous['settings']['reasoning_effort'] or 'none',
                   '--workers-per-endpoint', '4', '--endpoints', *previous['endpoints'],
                   '--serving-manifest', str(serving_manifest), '--output', str(run)]
        with (output / 'baseline.log').open('w') as log, (output / 'timing.log').open('w') as timer_log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            timer = subprocess.Popen([str(options.harness_python), 'scripts/experiments/time_run.py', str(run),
                                      '--pid', str(process.pid)], stdout=timer_log, stderr=subprocess.STDOUT)
            print(json.dumps({'model': model, 'phase': 'running', 'pid': process.pid, 'run': str(run)}), flush=True)
            code = process.wait()
            timer_code = timer.wait(timeout=15)
            if code or timer_code:
                raise RuntimeError(f'Run/observer failed: {code}/{timer_code}; inspect {output}')
        with (output / 'audit.log').open('w') as log:
            subprocess.run([str(options.harness_python), 'scripts/evaluation/audit.py', str(run), str(archive), '--split', str(options.split)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        print(json.dumps({'model': model, 'phase': 'audited', 'run': str(run)}), flush=True)
    finally:
        stop_servers(processes)
        for stream in streams:
            stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--harness-python', type=Path, default=ROOT / '.venv-harness/bin/python')
    parser.add_argument('--serving-python', type=Path, default=ROOT / '.venv-serving/bin/python')
    parser.add_argument('--vllm-bin', type=Path, default=ROOT / '.venv-serving/bin/vllm')
    parser.add_argument('--model-root', type=Path, default=ROOT / 'models')
    parser.add_argument('--split', type=Path, default=ROOT / 'data/splits/pilot-seed42.json')
    parser.add_argument('--cuda-home', type=Path, default=os.environ.get('CUDA_HOME'))
    parser.add_argument('--dry-run', action='store_true', help='Print relocated commands without starting processes')
    args = parser.parse_args()
    # Resolve user input before changing cwd; preserve venv executable symlinks.
    for key in ('archive', 'harness_python', 'serving_python', 'vllm_bin', 'model_root', 'split', 'cuda_home'):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.expanduser().absolute())
    args.runs = [p.expanduser().absolute() for p in args.runs]
    os.chdir(ROOT)
    for original in args.runs:
        previous = json.loads((original / 'manifest.json').read_text())
        model = previous['settings']['model']
        if args.dry_run:
            print(json.dumps({'model': model, 'cuda_home': str(args.cuda_home) if args.cuda_home else None,
                              'commands': [server_command(s, args.seed, model, args.serving_python,
                                                          args.vllm_bin, args.model_root)
                                           for s in previous['serving']['servers']]}, indent=2))
        else:
            for executable in (args.harness_python, args.serving_python, args.vllm_bin):
                if not executable.is_file() or not os.access(executable, os.X_OK):
                    parser.error(f'Executable is unavailable: {executable}')
            if not args.archive.is_file() or not args.split.is_file():
                parser.error('Archive and saved split must exist before launching replicas')
            verify_model_files(args.model_root, model, previous['serving']['model_manifest'])
            run_condition(original, args)


if __name__ == '__main__':
    main()
