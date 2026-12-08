"""Root-authorized, single-shot submission/observer. No retries or formal mutations.

Separate from reviewed diagnostic runner. Requires a SHA-bound gate attestation
from the responsible SWEEP observer, then rechecks the live own-user queue.
"""
import argparse
from contextlib import contextmanager,ExitStack
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import runner as r

MANIFEST='eb24bb768f558f96904962e402c2cb0b04df1d53f56ddf2abfe0879f8166e59a'
REVIEW='22cb8c05825d5d6a7c260552d42f0c3a6c6d7832a544458b98df6afe2d32963a'
INDICES={21,32,33,42,73,77,79,84,89,107,109,135,142,144,148,161,171,184,189,192,206,213,217,221}
FORMAL_ROOT=Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343')
SCHEDULER_LOCKS=(FORMAL_ROOT/'dispatcher.lock',FORMAL_ROOT/'recovery-v1/dispatcher.lock',FORMAL_ROOT/'recovery-v1/capacity8/observer.lock')
TERMINAL={'COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE'}

def query(argv):return subprocess.run(argv,text=True,capture_output=True,check=True,timeout=60).stdout

def live_gate():
    r.require(getpass.getuser()=='jianzhongchen','Wrong account')
    queue=query(['squeue','-h','-u','jianzhongchen','-o','%i|%T|%j|%N'])
    r.require(not queue.strip(),'Owned jobs still active')
    accounting=query(['sacct','--array','-X','-n','-P','-j','211976','-o','JobID%64,State%40,ExitCode,NodeList'])
    seen={}
    for line in accounting.splitlines():
        if not line.strip():continue
        job,state,exitcode,node,*_=[x.strip() for x in line.split('|')]
        if not job.startswith('211976_'):continue
        index=job.removeprefix('211976_')
        r.require(index.isdecimal(),'Unexpanded/unknown array entry')
        r.require(int(index) not in seen,'Duplicate accounting row')
        r.require(state.split()[0].rstrip('+') in TERMINAL,'Array child not terminal')
        seen[int(index)]={'state':state,'exitcode':exitcode,'node':node}
    r.require(set(seen)==INDICES,'Not all exact 24 children accounted for')
    prior={}
    for job in ('212084','212127','212155'):
        prior[job]=query(['sacct','-X','-n','-P','-j',job,'-o','JobID%64,State%40,ExitCode,NodeList'])
        r.require(terminal_accounting(prior[job],job),'Prior diagnostic not terminal: '+job)
    recovery=FORMAL_ROOT/'recovery-v1'
    state=r.read(recovery/'capacity8/state.json');r.require(state['status']=='paused','Capacity observer not paused')
    mutations={}
    for intent in (recovery/'capacity8').glob('[0-9]*/intent.json'):
        result=intent.parent/'result.json'
        r.require(result.exists() and r.read(result)['receipt_sha256']==r.read(intent)['receipt_sha256'],'Unfinished capacity mutation')
        mutations[str(intent)]={'intent_sha256':r.sha(intent),'result_sha256':r.sha(result)}
    r.require(set(Path(x).parent.name for x in mutations)=={'194482','211976'},'Unexpected override inventory')
    return {'own_queue':queue,'array_accounting':accounting,'cells':seen,'prior_diagnostic_accounting':prior,
            'observer_state_sha256':r.sha(recovery/'capacity8/state.json'),'completed_overrides':mutations}



@contextmanager
def hold_scheduler_locks():
    with ExitStack() as stack:
        for path in SCHEDULER_LOCKS:
            # Existing locks only: never create a parallel coordination file.
            stream=stack.enter_context(path.open('r'))
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def terminal_accounting(text,job):
    rows=[[x.strip() for x in line.split('|')] for line in text.splitlines() if line.strip()]
    return len(rows)==1 and len(rows[0])>=4 and rows[0][0]==job and bool(rows[0][1].split()) and rows[0][1].split()[0].rstrip('+') in TERMINAL


def main(gate,gate_sha,launcher_review_sha):
    r.require(os.environ.get('TMUX'),'Launch supervisor must run inside tmux')
    review_path=r.HERE/'launcher-review.json'
    r.require(r.sha(review_path)==launcher_review_sha,'Launcher review identity drift')
    launcher_review=r.read(review_path)
    r.require(launcher_review['status']=='passed' and launcher_review['launcher_sha256']==r.sha(__file__)
              and launcher_review['manifest_sha256']==MANIFEST and launcher_review['runner_review_sha256']==REVIEW,'Launcher review not bound')
    r.require(r.sha(gate)==gate_sha,'Gate attestation drift')
    g=r.read(gate)
    r.require(g['array_id']=='211976' and g['array_terminal'] is True and g['owned_queue_empty'] is True
              and g['observer_stopped'] is True and g['observer_lock_available'] is True and g['pending_mutation'] is False,'Observer not safe')
    for path,digest in g['evidence_files'].items():r.require(r.sha(path)==digest,'Gate evidence drift')
    r.require(g['evidence_files'],'Empty observer evidence')
    audit=r.OUTPUT_ROOT/'launch-v1';audit.mkdir(parents=True,exist_ok=True)
    with (audit/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r.require(not (audit/'intent.json').exists(),'Existing intent: do not resubmit, reconcile manually')
        flags={'signal':None}
        def stop(sig,frame):flags['signal']=sig
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        with hold_scheduler_locks():
            # This imports only the CPU source/contract verifier, never Torch/SAPIEN.
            r.validate_manifest(r.HERE/'manifest.json',MANIFEST)
            r.require(r.sha(r.HERE/'review.json')==REVIEW,'Review drift')
            review=r.read(r.HERE/'review.json')
            r.require(review['status']=='passed' and review['manifest_sha256']==MANIFEST and review['bundle_files_sha256']['runner.py']==r.sha(r.HERE/'runner.py'),'Review not current')
            snapshot=live_gate()
            r.require(flags['signal'] is None,'Cancelled during gate verification')
            command=['env','PYTHONHASHSEED=0',str(r.REPO/'.venv/bin/python'),str(r.HERE/'runner.py'),'run','--manifest',str(r.HERE/'manifest.json'),'--digest',MANIFEST,'--review-sha',REVIEW]
            argv=['sbatch','--partition=gpu','--parsable','--job-name=sweep-dynamic-readback-59','--nodelist=node5','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time=01:30:00','--no-requeue',
                  '--chdir='+str(r.REPO),'--output='+str(r.OUTPUT_ROOT/'%j.slurm.log'),
                  '--comment=diagnostic-only 211976_33 fixed59 full RGBD/state transport compatibility; no policy or formal retry','--wrap=exec '+shlex.join(command)]
            r.write(audit/'intent.json',{'time':time.time(),'root_authorized':True,'diagnostic_only':True,'gate':str(gate),'gate_sha256':gate_sha,'launcher_sha256':r.sha(__file__),
                'manifest_sha256':MANIFEST,'review_sha256':REVIEW,'launcher_review_sha256':launcher_review_sha,'argv':argv,'live_gate':snapshot})
            r.require(flags['signal'] is None,'Cancelled after intent: no submit')
            try:response=subprocess.run(argv,text=True,capture_output=True,timeout=60)
            except BaseException as exc:
                r.write(audit/'submission-unknown.json',{'time':time.time(),'error_type':type(exc).__name__,'no_automatic_retry':True});raise
            r.write(audit/'submission-response.json',{'returncode':response.returncode,'stdout':response.stdout,'stderr':response.stderr,'time':time.time()})
            r.require(response.returncode==0 and response.stdout.strip().isdecimal(),'Unknown submission response: reconcile, never retry')
            job=response.stdout.strip()
            r.write(audit/'receipt.json',{'job_id':job,'intent_sha256':r.sha(audit/'intent.json'),'response_sha256':r.sha(audit/'submission-response.json'),'time':time.time()})
        print(json.dumps({'submitted_job':job,'receipt':str(audit/'receipt.json')}),flush=True)
        start=time.monotonic()
        with (audit/'supervision.jsonl').open('x',buffering=1) as log:
            while flags['signal'] is None and time.monotonic()-start<6000:
                try:
                    owned=query(['squeue','-h','-u','jianzhongchen','-o','%i|%T|%N'])
                    queue='\n'.join(x for x in owned.splitlines() if x.split('|')[0]==job)
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                    log.write(json.dumps({'time':time.time(),'status':'waiting_query','error_type':type(exc).__name__})+'\n');time.sleep(30);continue
                log.write(json.dumps({'time':time.time(),'queue':queue})+'\n')
                if not queue.strip():
                    try:accounting=query(['sacct','-X','-n','-P','-j',job,'-o','JobID%64,State%40,ExitCode,NodeList,Elapsed'])
                    except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                        log.write(json.dumps({'time':time.time(),'status':'waiting_accounting','error_type':type(exc).__name__})+'\n');time.sleep(30);continue
                    if terminal_accounting(accounting,job):
                        r.write(audit/'offqueue.json',{'time':time.time(),'job_id':job,'squeue':queue,'sacct':accounting,'result_directory':str(r.OUTPUT_ROOT/job)})
                        return
                    log.write(json.dumps({'time':time.time(),'status':'awaiting_accounting','sacct':accounting})+'\n')
                time.sleep(30)
        r.write(audit/'observer-stopped.json',{'time':time.time(),'job_id':job,'signal':flags['signal'],'slurm_job_preserved':True})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gate',type=Path,required=True);p.add_argument('--gate-sha',required=True);p.add_argument('--launcher-review-sha',required=True);a=p.parse_args();main(a.gate,a.gate_sha,a.launcher_review_sha)
