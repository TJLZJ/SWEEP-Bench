"""Wait for an atomic checkpoint publication, verify it, and submit one pilot array.

A durable submit intent makes ambiguous scheduler/connection failures fail closed.
This controller never launches formal evaluation or additional training.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from checkpoint_manifest import verify
from matrix import matrix
from protocol import identity


def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def submit_once(state,command):
    submitted=state/'submitted.json'
    if submitted.exists():return json.loads(submitted.read_text())['job_id']
    intent=state/'submit-intent.json'
    if intent.exists():
        raise RuntimeError(f'Unresolved submit intent at {intent}: inspect squeue/sacct before any explicit recovery; automatic resubmission is forbidden')
    atomic_json(intent,{'command':command,'created_at':datetime.datetime.now().astimezone().isoformat()})
    reply=subprocess.check_output(command,text=True).strip()
    job_id=reply.split(';')[0]
    if not job_id.isdigit():raise RuntimeError(f'Unexpected sbatch acknowledgement: {reply}')
    atomic_json(submitted,{'job_id':job_id,'acknowledgement':reply})
    return job_id


FAILURE_STATES={'BOOT_FAIL','CANCELLED','DEADLINE','FAILED','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','REVOKED','SPECIAL_EXIT','TIMEOUT'}


def parse_accounting(text,job):
    expected={f'{job}_{i}' for i in range(6)}
    states={}
    for line in text.splitlines():
        parts=[x.strip() for x in line.split('|')]
        if len(parts)>=3 and parts[0] in expected:
            states[parts[0]]={'state':parts[1].split()[0],'exit_code':parts[2]}
    return states


def wait_accounting(fetch,job,attempts=12,pause=time.sleep):
    expected={f'{job}_{i}' for i in range(6)}
    states={}
    for attempt in range(attempts):
        states=parse_accounting(fetch(),job)
        if any(x['state'] in FAILURE_STATES or (x['state']=='COMPLETED' and x['exit_code']!='0:0') for x in states.values()):
            raise RuntimeError(f'Failed pilot array: {states}')
        if set(states)==expected and all(x=={'state':'COMPLETED','exit_code':'0:0'} for x in states.values()):return states
        if attempt+1<attempts:pause(10)
    raise RuntimeError(f'Incomplete/nonterminal pilot accounting after bounded wait: {states}')


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--checkpoint-id',required=True);p.add_argument('--step',type=int,default=200)
    p.add_argument('--state',type=Path,required=True);p.add_argument('--concurrency',type=int,default=1)
    a=p.parse_args();assert os.environ.get('TMUX'),'Run the persistent dispatcher inside tmux'
    assert 1<=a.concurrency<=2 and len(a.checkpoint_id)==64
    root=Path(__file__).resolve().parents[2];os.chdir(root)
    a.state.mkdir(parents=True,exist_ok=True)
    lock=(a.state/'dispatcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    contract={'checkpoint':str(a.checkpoint.resolve()),'checkpoint_id':a.checkpoint_id,'step':a.step,
              'task':'ConveyorAxleSeat-v0','horizon':10,'concurrency':a.concurrency,'protocol':identity()}
    contract_path=a.state/'contract.json'
    if contract_path.exists():assert json.loads(contract_path.read_text())==contract,'Dispatcher contract changed'
    else:atomic_json(contract_path,contract)
    if (a.state/'pilot-complete.json').exists():
        print('PILOT_ALREADY_COMPLETE',flush=True);return
    print('WAITING_FOR_PUBLISHED_CHECKPOINT',a.checkpoint,flush=True)
    while not (a.checkpoint/'checkpoint-manifest.json').is_file():time.sleep(20)
    verified=verify(a.checkpoint,full=True)
    assert verified['checkpoint_id']==a.checkpoint_id and verified['training_step']==a.step
    run=json.loads((a.checkpoint/'run.json').read_text())
    assert run['task']==contract['task'] and run['horizon']==10 and run['full_finetune'] and run['parameter_dtype']=='float32'
    assert identity()==contract['protocol'],'Evaluation implementation changed while waiting'
    atomic_json(a.state/'checkpoint-verified.json',{'checkpoint_id':verified['checkpoint_id'],'step':verified['training_step'],'files':len(verified['files']),'full_sha256':True})
    cells=matrix('pilot',a.checkpoint)
    manifest={'stage':'pilot','protocol':contract['protocol'],'checkpoint_id':a.checkpoint_id,'cells':cells,'total_episodes':120}
    contents=json.dumps(manifest,indent=2).encode();digest=hashlib.sha256(contents).hexdigest()
    snapshot=a.state/f'{digest}.json'
    if snapshot.exists():assert snapshot.read_bytes()==contents
    else:
        with snapshot.open('xb') as f:f.write(contents)
        snapshot.chmod(0o444)
    logs=Path('/shared/public')/os.environ['USER']/'SWEEP-Bench/logs';logs.mkdir(parents=True,exist_ok=True)
    name=f'sweep-pi05-pilot-{a.checkpoint_id[:12]}'
    command=['sbatch','--parsable',f'--job-name={name}',f'--array=0-5%{a.concurrency}',
             'scripts/pi05/evaluate_matrix.sbatch',str(snapshot),digest]
    job=submit_once(a.state,command);print('PILOT_SUBMITTED',job,flush=True)
    while True:
        queued=subprocess.check_output(['squeue','--noheader','--user',os.environ['USER'],'--format=%i'],text=True).splitlines()
        if not any(x.strip()==job or x.strip().startswith(job+'_') for x in queued):break
        time.sleep(20)
    def accounting():
        text=subprocess.check_output(['sacct','--array','-n','-X','-j',job,'--format=JobID%64,State%40,ExitCode','--parsable2'],text=True)
        atomic_json(a.state/'slurm-final.json',parse_accounting(text,job))
        return text
    wait_accounting(accounting,job)
    base=Path('/shared/public')/os.environ['USER']/'SWEEP-Bench/pi05/evaluations'
    results=[base/f"{job}_{i}-{c['mode']}-e{c['execute']}-s{c['seed']}-v{c['speed']}"/'episodes/results.json' for i,c in enumerate(cells)]
    summary=a.state/'pilot-summary.json'
    subprocess.run([str(root/'.venv/bin/python'),'scripts/pi05/summarize.py',*map(str,results),
                    '--expected-episodes','20','--stage','pilot','--output',str(summary)],check=True)
    atomic_json(a.state/'pilot-complete.json',{'checkpoint_id':a.checkpoint_id,'job_id':job,'summary':str(summary),'episodes':120})
    print('PILOT_COMPLETE',summary,flush=True)


if __name__=='__main__':main()
