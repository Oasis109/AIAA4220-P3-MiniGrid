"""Run all six prespecified retraining jobs, with two independent CPU jobs at a time."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('runs/retrain_entropy001')
CONFIG='configs/formal_entropy001.json'
JOBS=[(method,seed) for seed in (2,0,1) for method in ('baseline','curriculum')]

def write_status(data):
    temp=ROOT/'status.tmp'
    temp.write_text(json.dumps(data,indent=2))
    temp.replace(ROOT/'status.json')

def job(method,seed):
    log=ROOT/f'{method}_seed_{seed}.log'
    with log.open('w') as stream:
        result=subprocess.run([sys.executable,'-u','train.py','--config',CONFIG,
            '--method',method,'--seed',str(seed),'--output',str(ROOT),'--device','cpu'],
            stdout=stream,stderr=subprocess.STDOUT)
    return result.returncode

def main():
    ROOT.mkdir(parents=True,exist_ok=False)
    env=os.environ
    env.setdefault('MPLCONFIGDIR','/tmp/aiaa4220-matplotlib')
    state=dict(status='running',config=CONFIG,concurrent_jobs=2,
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        jobs=[dict(method=m,seed=s,status='queued') for m,s in JOBS])
    write_status(state)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(job,m,s):(m,s) for m,s in JOBS}
        for future in concurrent.futures.as_completed(futures):
            m,s=futures[future]
            try:code=future.result()
            except Exception as exc:
                code=-1
                print(m,s,repr(exc),flush=True)
            record=next(x for x in state['jobs'] if x['method']==m and x['seed']==s)
            record.update(status='complete' if code==0 else 'failed',returncode=code)
            write_status(state)
            print(m,s,'finished',code,flush=True)
    if any(x['status']=='failed' for x in state['jobs']):
        state['status']='failed';write_status(state);sys.exit(1)
    state['status']='analyzing';write_status(state)
    with (ROOT/'analysis.log').open('w') as stream:
        result=subprocess.run([sys.executable,'analyze.py','--runs',str(ROOT),
            '--output','outputs/retrain_entropy001'],stdout=stream,stderr=subprocess.STDOUT)
    state['status']='complete' if result.returncode==0 else 'analysis_failed'
    state['finished_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    write_status(state)
    print(state['status'],flush=True)

if __name__=='__main__':main()
