"""Local tmux: verified completed training -> shared relay -> formal dispatcher.

The remote dispatcher gates its single first cell before the remaining %4 array.
No failed submissions are automatically retried. Original FP32 bytes are kept.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from queue_train import atomic,read
from provenance import sha256
from transfer_checkpoint import stop

ROOT=Path(__file__).resolve().parents[2]
SOURCE='/root/Projects/SWEEP-Bench'
TARGET='/shared/home/jianzhongchen/Projects/SWEEP-Bench'
OUTPUT='/shared/public/jianzhongchen/SWEEP-Bench/pi05'
TRANSFER_LOCK=Path('/Users/tjlzj/Projects/Dynamic/.locks/pi05-secondary-transfer.lock')
CANCEL={'signal':None}


def cancelled():
    if CANCEL['signal'] is not None:raise InterruptedError(f"Follower cancelled: {CANCEL['signal']}")


def execute(argv,timeout=600,pass_fds=(),grace=5):
    cancelled()
    # Signal handlers only set a flag, so Popen cannot lose a newly-created handle.
    p=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True,pass_fds=pass_fds)
    deadline=time.monotonic()+timeout
    try:
        while True:
            cancelled()
            if time.monotonic()>deadline:raise TimeoutError(f'Command exceeded {timeout}s')
            try:stdout,stderr=p.communicate(timeout=.5);break
            except subprocess.TimeoutExpired:pass
        if p.returncode:raise RuntimeError(f'Command failed {p.returncode}: {stderr[-5000:]}')
        return stdout.strip()
    except BaseException:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:p.wait(timeout=grace)
        except subprocess.TimeoutExpired:pass
        raise
    finally:
        stop(p);p.stdout.close();p.stderr.close()


def ssh(host,args,timeout=600):
    return execute(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',host,shlex.join(args)],timeout)


def remote(action,*args,source=False,timeout=900):
    project=SOURCE if source else TARGET;host='wuwen-2' if source else '4090-40ka'
    python='python3' if source else project+'/.venv/bin/python'
    result=ssh(host,['env','PYTHONPATH='+project+':'+project+'/scripts/pi05',python,
        project+'/scripts/pi05/formal_remote.py',action,*map(str,args)],timeout)
    return json.loads(result.splitlines()[-1])


def remote_python(code,*args):
    return ssh('4090-40ka',['python3','-c',code,*map(str,args)])


def transfer(training,state):
    TRANSFER_LOCK.parent.mkdir(exist_ok=True,parents=True)
    with TRANSFER_LOCK.open('a') as gate:
        # No GPU/run lock is held while waiting, and cancellation stays responsive.
        while True:
            cancelled()
            try:fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:time.sleep(.5)
        receipt=state/'transfer.json'
        output=execute([sys.executable,str(ROOT/'scripts/pi05/transfer_checkpoint.py'),
            '--source-host','wuwen-2','--source',training['checkpoint'],'--target-host','4090-40ka',
            '--destination-root',OUTPUT+'/checkpoints/formal','--checkpoint-id',training['checkpoint_id'],
            '--state',str(receipt),'--workers','8'],timeout=21600,pass_fds=(gate.fileno(),),grace=60)
        (state/'transfer.log').write_text(output+'\n')
        value=read(receipt)
        assert value['checkpoint_id']==training['checkpoint_id'] and value['destination']==OUTPUT+'/checkpoints/formal/'+training['checkpoint_id']
        return value


def start_remote(prepared,state):
    intent=state/'dispatch-intent.json'
    assert not intent.exists(),'Unresolved remote dispatch intent: inspect tmux and receipts; no blind restart'
    session='sweep-formal-'+Path(prepared['output']).name
    argv=['env','PYTHONPATH='+TARGET+':'+TARGET+'/scripts/pi05',TARGET+'/.venv/bin/python',TARGET+'/scripts/pi05/formal_remote.py',
        'dispatch','--contract',prepared['path'],'--digest',prepared['sha256']]
    command=shlex.join(argv)+' > '+shlex.quote(prepared['output']+'/dispatcher.log')+' 2>&1'
    atomic(intent,{'session':session,'command':command,'time':time.time()})
    remote_python('import subprocess,sys;subprocess.run(["tmux","new-session","-d","-s",sys.argv[1],sys.argv[2]],check=True)',session,command)
    atomic(state/'dispatch-started.json',{'session':session,'prepared':prepared})


def check_remote(prepared,session):
    return json.loads(remote_python('''import json,sys,subprocess
from pathlib import Path
p=Path(sys.argv[1]);value={}
for name in ('complete.json','failed-stopped.json','first-cell-gate.json'):
 if (p/name).exists():
  x=json.loads((p/name).read_text());value[name]=x if name!='first-cell-gate.json' else {'status':x['status'],'resources':x['resources']}
value['tmux_alive']=subprocess.run(['tmux','has-session','-t',sys.argv[2]],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
print(json.dumps(value))
''',prepared['output'],session))


def main():
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);a=p.parse_args()
    assert os.environ.get('TMUX'),'Run persistent local follower in tmux'
    def mark(signum,frame):CANCEL['signal']=signum
    signal.signal(signal.SIGTERM,mark);signal.signal(signal.SIGINT,mark)
    a.state.mkdir(parents=True,exist_ok=True)
    with (a.state/'follower.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=a.state/'state.json'
        identity={n:sha256(ROOT/'scripts/pi05'/n) for n in ('formal_follow.py','transfer_checkpoint.py','queue_train.py','provenance.py')}
        value=read(status) if status.exists() else {'status':'waiting_training','evaluation':remote('snapshot'),'local_code':identity}
        assert value['local_code']==identity and value['evaluation']==remote('snapshot')
        assert not value.get('error'),'Previous failure; manual investigation required'
        atomic(status,value)
        try:
            while True:
                cancelled()
                if value['status']=='complete':return
                if value['status']=='waiting_training':
                    train=remote('training',source=True);value['training_check']=train
                    if train['ready']:value.update(status='transferring',training=train)
                    atomic(status,value)
                if value['status']=='transferring':
                    assert remote('training',source=True)==value['training']
                    value['transfer']=transfer(value['training'],a.state)
                    value['prepared']=remote('prepare','--training',json.dumps(value['training']),
                        '--evaluation',json.dumps(value['evaluation']))
                    value['status']='ready_dispatch';atomic(status,value)
                if value['status']=='ready_dispatch':
                    start_remote(value['prepared'],a.state)
                    value['status']='evaluating';atomic(status,value)
                if value['status']=='evaluating':
                    started=read(a.state/'dispatch-started.json');assert started['prepared']==value['prepared']
                    check=check_remote(value['prepared'],started['session']);value['remote_check']=check
                    if 'failed-stopped.json' in check:raise RuntimeError('Formal dispatcher failed: '+str(check['failed-stopped.json']))
                    if 'complete.json' in check:value['status']='complete'
                    elif not check['tmux_alive']:raise RuntimeError('Dispatcher ended without complete receipt')
                    atomic(status,value)
                    if value['status']=='complete':return
                for _ in range(60):cancelled();time.sleep(1)
        except BaseException as error:
            value['error']=repr(error);atomic(status,value);raise


if __name__=='__main__':main()
