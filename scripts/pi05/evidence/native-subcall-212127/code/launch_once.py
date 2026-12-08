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

MANIFEST='a52a518657be10c7ddb23c672c1254d9607d9b73e2a9aabb8dc230c6ff6ab1a1'
REVIEW='891c563cefd5797506bc512a9a3e211cc2c8a081b5e94d9fab5893ea06ce6502'
INDICES={21,32,33,42,73,77,79,84,89,107,109,135,142,144,148,161,171,184,189,192,206,213,217,221}
FORMAL_ROOT=r.OUTPUT_ROOT.parent.parent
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
    prior=query(['sacct','-X','-n','-P','-j','212084','-o','JobID%64,State%40,ExitCode,NodeList'])
    r.require(terminal_accounting(prior,'212084'),'Prior diagnostic not terminal')
    return {'own_queue':queue,'array_accounting':accounting,'cells':seen,'prior_diagnostic_accounting':prior}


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


def main(gate,gate_sha):
    r.require(os.environ.get('TMUX'),'Launch supervisor must run inside tmux')
    r.require(r.sha(gate)==gate_sha,'Gate attestation drift')
    g=r.read(gate)
    r.require(g['array_id']=='211976' and g['array_terminal'] is True and g['owned_queue_empty'] is True
              and g['observer_stopped'] is True and g['observer_lock_available'] is True and g['pending_mutation'] is False,'Observer not safe')
    for path,digest in g['evidence_files'].items():r.require(r.sha(path)==digest,'Gate evidence drift')
    r.require(g['evidence_files'],'Empty observer evidence')
    audit=r.OUTPUT_ROOT/'launch-v2';audit.mkdir(parents=True,exist_ok=True)
    with (audit/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r.require(not (audit/'intent.json').exists(),'Existing intent: do not resubmit, reconcile manually')
        flags={'signal':None}
        def stop(sig,frame):flags['signal']=sig
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        with hold_scheduler_locks():
            # This imports only the CPU source/contract verifier, never Torch/SAPIEN.
            r.validate_manifest(r.HERE/'runner-manifest.json',MANIFEST)
            r.require(r.sha(r.HERE/'runner-review.json')==REVIEW,'Review drift')
            review=r.read(r.HERE/'runner-review.json')
            r.require(review['status']=='passed' and review['manifest_sha256']==MANIFEST and review['runner_sha256']==r.sha(r.HERE/'runner.py'),'Review not current')
            snapshot=live_gate()
            r.require(flags['signal'] is None,'Cancelled during gate verification')
            command=[str(r.REPO/'.venv/bin/python'),str(r.HERE/'runner.py'),'run','--manifest',str(r.HERE/'runner-manifest.json'),'--digest',MANIFEST,'--review-sha',REVIEW]
            argv=['sbatch','--partition=gpu','--parsable','--job-name=sweep-subcall-33-v2','--nodelist=node5','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time=01:30:00','--no-requeue',
                  '--chdir='+str(r.REPO),'--output='+str(r.OUTPUT_ROOT/'%j.slurm.log'),
                  '--comment=diagnostic-only v2 nullable fix; 211976_33 seed30028 prefix59 bare+marked; no formal retry','--wrap=exec '+shlex.join(command)]
            r.write(audit/'intent.json',{'time':time.time(),'root_authorized':True,'diagnostic_only':True,'gate':str(gate),'gate_sha256':gate_sha,'launcher_sha256':r.sha(__file__),
                'manifest_sha256':MANIFEST,'review_sha256':REVIEW,'argv':argv,'live_gate':snapshot})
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
                queue=query(['squeue','-h','-j',job,'-o','%i|%T|%N'])
                log.write(json.dumps({'time':time.time(),'queue':queue})+'\n')
                if not queue.strip():
                    accounting=query(['sacct','-X','-n','-P','-j',job,'-o','JobID%64,State%40,ExitCode,NodeList,Elapsed'])
                    if terminal_accounting(accounting,job):
                        r.write(audit/'offqueue.json',{'time':time.time(),'job_id':job,'squeue':queue,'sacct':accounting,'result_directory':str(r.OUTPUT_ROOT/job)})
                        return
                    log.write(json.dumps({'time':time.time(),'status':'awaiting_accounting','sacct':accounting})+'\n')
                time.sleep(30)
        r.write(audit/'observer-stopped.json',{'time':time.time(),'job_id':job,'signal':flags['signal'],'slurm_job_preserved':True})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gate',type=Path,required=True);p.add_argument('--gate-sha',required=True);a=p.parse_args();main(a.gate,a.gate_sha)
