"""Use an already provisioned Gemma server; never allocate or stop GPUs."""
import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from local_experiment.settings import ENDPOINT, MODEL

ROOT = Path(__file__).resolve().parents[1]

def command(*args):
    return [sys.executable, '-m', 'local_experiment.run_fixed', *map(str, args)]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    # Advisory lock prevents two campaigns on the same output directory.
    import fcntl
    output.mkdir(parents=True,exist_ok=True)
    with (output/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with urllib.request.urlopen(ENDPOINT.rstrip('/')+'/models',timeout=10) as response:
            assert MODEL in {m['id'] for m in json.load(response)['data']}
        for seed in (0,1):
            train=output/f'train-seed{seed}'
            subprocess.run(command('--phase','train','--seed',seed,'--output',train),cwd=ROOT,check=True)
            subprocess.run([sys.executable,'-m','local_experiment.audit',str(train)],cwd=ROOT,check=True)
            memory=train/'cases/0249/memory'
            for infer in (0,1):
                holdout=output/f'holdout-train{seed}-infer{infer}'
                workers=[]
                try:
                    for shard in range(4):
                        workers.append(subprocess.Popen(command('--phase','holdout','--seed',infer,
                            '--output',holdout,'--memory',memory,'--shards',4,'--shard',shard),cwd=ROOT))
                    codes=[p.wait() for p in workers]
                    if any(codes): raise RuntimeError(f'Test set worker failed: {codes}; inspect traces before resuming')
                finally:
                    for worker in workers:
                        if worker.poll() is None: worker.terminate()
                    for worker in workers: worker.wait()
                subprocess.run([sys.executable,'-m','local_experiment.audit',str(holdout)],cwd=ROOT,check=True)
        subprocess.run([sys.executable,'-m','local_experiment.audit','--all',str(output)],cwd=ROOT,check=True)

if __name__=='__main__': main()
