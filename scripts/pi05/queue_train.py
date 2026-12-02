"""One-shot conditional GPU7 handoff: approved SWEEP 200 -> 10000 continuation.

Stdlib-only while waiting. No GPU/run lock is held until LIBERO's exact final
receipt and normal exit, memory, storage and the accepted pilot all pass.
A durable start intent prevents automatic retries after an ambiguous launch.
"""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import itertools
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from provenance import fingerprints, sha256

ROOT=Path('/root/Projects/SWEEP-Bench')
PUBLIC=Path('/mnt/public/jzc')
RUN_ROOT=PUBLIC/'SWEEP-Bench/runs/v1'
RUN=RUN_ROOT/'pi05_sweep_ConveyorAxleSeat-v0_h10/seed42'
DATA=PUBLIC/'SWEEP-Bench/data/pi05-v1'
BASE=PUBLIC/'.cache/openpi/openpi-assets/checkpoints/pi05_base/params'
LIBERO=PUBLIC/'LIBERO-Dynamic/runs/v1/pilot-fsdp1/pi05_libero_dynamic_libero_spatial_task00_h10/seed42'
LIBERO_LOG=PUBLIC/'LIBERO-Dynamic/logs/train10000.log'
GPU_LOCK=PUBLIC/'.locks/pi05-gpu-7.lock'
RUN_LOCK=RUN_ROOT/'.locks/ConveyorAxleSeat-v0-h10.lock'
HOST='is-ddppdr3agepkqfzg-devmachine-0'
GPU_UUID='GPU-d005e95a-93d5-94b7-30ca-02f49f5af15a'
PROTOCOL='38b1dfb04ce9b5ca9257c9b2bcb7ee520509d38350d85bcfbfdd56873d004c2b'
CID='47b0dac4488185664f3f49e87123ce1eb5d627754d022b0b1d35306e29f31aad'
OPENPI='d711565315886bb571dfcb12a1288a99cfee1857'
MIN_FREE=110_000_000_000
EXPECTED={'task':'ConveyorAxleSeat-v0','horizon':10,'seed':42,'batch_size':32,
    'fsdp_devices':1,'openpi_commit':OPENPI,'full_finetune':True,'ema':None,
    'compute_dtype':'bfloat16','parameter_dtype':'float32','learning_rate':2.5e-5,
    'warmup_steps':1000,'lr_decay_steps':30000,'control_frequency':20,'prompt_mode':'episode_language'}


def read(path):return json.loads(path.read_text())


def atomic(path,value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def validate_pilot(value):
    assert value['stage']=='pilot' and value['protocol_id']==PROTOCOL and value['checkpoint_id']==CID
    assert value['paired_initial_states_verified'] is True
    assert value['pairing_rule']=={'schema':'strict_scene_bounded_rgb_v2','shape':[224,224,3],
        'max_abs':4,'mean_abs':.001,'changed_pixel_fraction':.001}
    cells=value['combined_seed_batches'];conditions={(m,e) for m in ('sync','async','rtc') for e in (3,10)}
    assert len(cells)==6 and {(x['mode'],x['execute']) for x in cells}==conditions
    assert len(set(value['artifact_checks']))==6
    for x in cells:
        assert x['n']==20 and x['task']==EXPECTED['task'] and x['speed']==.25 and x['background_scope']=='official_table_subset'
    groups=value['initial_image_comparisons']
    assert len(groups)==20 and {g['seed'] for g in groups}==set(range(10000,10020))
    labels={f'{m}-e{e}' for m,e in conditions}
    pairs={frozenset(p) for p in itertools.combinations(labels,2)}
    for g in groups:
        assert g['task']==EXPECTED['task'] and g['speed']==.25 and g['background_scope']=='official_table_subset'
        ps=g['comparisons'];assert len(ps)==15 and {frozenset((p['left'],p['right'])) for p in ps}==pairs
        for p in ps:
            assert set(p['views'])=={'fixed_cam','wrist_cam'}
            for v in p['views'].values():
                assert 0<=v['max_abs']<=4 and 0<=v['mean_abs']<=.001 and 0<=v['changed_pixel_fraction']<=.001


def validate_training():
    assert socket.gethostname()==HOST,'Wrong host'
    meta=read(RUN/'run.json')
    assert all(meta.get(k)==v for k,v in EXPECTED.items()),'Training identity changed'
    assert meta['requested_steps']==200 and read(RUN/'completed.json')['steps']==200
    assert meta['base_params']==str(BASE) and meta['data']==str(DATA)
    assert read(DATA/'manifest.json')['tasks'][EXPECTED['task']]['prompt']==meta['prompt']
    current=fingerprints(ROOT,DATA,EXPECTED['task'],OPENPI)
    assert all(meta[k]==v for k,v in current.items()),'Training/data fingerprint changed'
    assert (RUN/'200/train_state').is_dir() and (RUN/'200/_CHECKPOINT_METADATA').is_file()
    assert sorted(int(p.name) for p in RUN.iterdir() if p.is_dir() and p.name.isdecimal())==[200]
    manifest=read(RUN/'best-step-200/checkpoint-manifest.json')
    assert manifest['checkpoint_id']==CID and manifest['training_step']==200
    return {'run':meta,'resume_step':200,'target_step':10000,'gpu_uuid':GPU_UUID,
            'pilot_protocol_id':PROTOCOL,'queue_code_sha256':sha256(Path(__file__)),
            'launch_code_sha256':{n:sha256(ROOT/'scripts/pi05'/n) for n in ('run_python.sh','launch_train.sh')}}


def predecessor_ready(run=LIBERO,log=LIBERO_LOG):
    tail=[]
    if log.exists():
        # Read a bounded tail, not the growing multi-hour training log.
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-65536));tail=f.read().decode(errors='replace').splitlines()
        if tail and tail[-1].startswith('LIBERO_TRAIN_EXIT=') and tail[-1]!='LIBERO_TRAIN_EXIT=0':
            raise RuntimeError(f'LIBERO failed: {tail[-1]}; stop handoff')
    complete=run/'completed.json'
    if not complete.exists():return False
    value=read(complete)
    if value.get('steps')!=10000:return False
    meta=read(run/'run.json')
    assert meta['task']=='libero_spatial_task00' and meta['horizon']==10 and meta['requested_steps']==10000
    assert meta['batch_size']==32 and meta['fsdp_devices']==1 and meta['openpi_commit']==OPENPI
    return bool(tail) and tail[-1]=='LIBERO_TRAIN_EXIT=0' and any(x.startswith('TRAINING_COMPLETE') for x in tail)


def readiness():
    if not predecessor_ready():return False,'waiting_for_libero_completed10000_and_exit0'
    row=subprocess.check_output(['nvidia-smi','-i','7','--query-gpu=uuid,memory.used',
        '--format=csv,noheader,nounits'],text=True).strip().split(',')
    assert row[0].strip()==GPU_UUID,'GPU7 identity changed'
    if int(row[1])>=512:return False,'waiting_for_gpu7_memory_below_512MiB'
    stat=os.statvfs(PUBLIC);free=stat.f_bavail*stat.f_frsize
    if free<MIN_FREE:return False,f'waiting_for_110GB_free_current_{free}'
    return True,'ready'


@contextmanager
def try_lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:yield None;return
        try:yield stream.fileno()
        finally:fcntl.flock(stream,fcntl.LOCK_UN)


def command():
    return ['bash','scripts/pi05/run_python.sh','scripts/pi05/train.py','--task',EXPECTED['task'],
        '--horizon','10','--steps','10000','--batch-size','32','--fsdp-devices','1',
        '--data',str(DATA),'--base-params',str(BASE),'--output',str(RUN_ROOT),'--resume','--validate-every','1000']


def cleanup(proc,grace=5):
    def send(sig):
        try:os.killpg(proc.pid,sig)
        except ProcessLookupError:pass
    def alive():
        try:os.killpg(proc.pid,0);return True
        except ProcessLookupError:return False
    send(signal.SIGTERM);deadline=time.monotonic()+grace
    while alive() and time.monotonic()<deadline:proc.poll();time.sleep(.05)
    if alive():send(signal.SIGKILL)
    proc.wait(timeout=5)


def launch_once(state,contract,lock_fds,cancel,argv=None,env=None,cwd=ROOT):
    intent=state/'start-intent.json'
    # Exclusive creation, flush and directory fsync precede Popen. Never retry an intent.
    with intent.open('x') as f:
        json.dump({'contract':contract,'command':argv or command(),'created_at':time.time()},f,indent=2)
        f.flush();os.fsync(f.fileno())
    fd=os.open(state,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    if cancel['signal'] is not None:raise InterruptedError('Cancelled before launch')
    with (state/'train10000.log').open('x') as log:
        proc=subprocess.Popen(argv or command(),cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,
            start_new_session=True,pass_fds=tuple(lock_fds))
        try:
            atomic(state/'started.json',{'pid':proc.pid,'time':time.time()})
            while True:
                if cancel['signal'] is not None:raise InterruptedError('Queue cancelled')
                try:code=proc.wait(timeout=.5);break
                except subprocess.TimeoutExpired:pass
        finally:cleanup(proc)
    atomic(state/'trainer-exit.json',{'returncode':code,'time':time.time()})
    if code:raise RuntimeError(f'Trainer exited {code}; no automatic restart')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--pilot-summary',type=Path,required=True);parser.add_argument('--pilot-sha256',required=True)
    args=parser.parse_args();args.state.mkdir(parents=True,exist_ok=True)
    cancel={'signal':None}
    def mark(signum,frame):cancel['signal']=signum
    signal.signal(signal.SIGTERM,mark);signal.signal(signal.SIGINT,mark)
    with try_lock(args.state/'queue.lock') as queue_lock:
        assert queue_lock is not None,'Queue already active'
        if (args.state/'failed-stopped.json').exists():raise RuntimeError('Prior failure requires explicit investigation; use no automatic restart')
        if (args.state/'start-intent.json').exists():raise RuntimeError('Start intent exists: inspect receipts; never automatically relaunch')
        try:
            assert sha256(args.pilot_summary)==args.pilot_sha256
            validate_pilot(read(args.pilot_summary))
            contract={**validate_training(),'pilot_summary_sha256':args.pilot_sha256,'minimum_free_bytes':MIN_FREE}
            if (args.state/'contract.json').exists():assert read(args.state/'contract.json')==contract
            else:atomic(args.state/'contract.json',contract)
            while True:
                if cancel['signal'] is not None:raise InterruptedError('Queue cancelled')
                ready,reason=readiness()
                if ready:
                    with ExitStack() as stack:
                        run_fd=stack.enter_context(try_lock(RUN_LOCK))
                        gpu_fd=stack.enter_context(try_lock(GPU_LOCK)) if run_fd is not None else None
                        if run_fd is not None and gpu_fd is not None:
                            ready,reason=readiness()  # recheck under both locks
                            if ready:
                                assert validate_training()=={k:v for k,v in contract.items() if k not in ('pilot_summary_sha256','minimum_free_bytes')}
                                env=os.environ.copy()
                                for key in ('JAX_PLATFORMS','JAX_PLATFORM_NAME'):env.pop(key,None)
                                env.update(CUDA_VISIBLE_DEVICES='7',XLA_PYTHON_CLIENT_MEM_FRACTION='0.90',
                                    OPENPI_DATA_HOME=str(PUBLIC/'.cache/openpi'),OMP_NUM_THREADS='8',
                                    PI05_PYTHON='/root/Projects/ReflexBench/.pi05-venv/bin/python')
                                launch_once(args.state,contract,[run_fd,gpu_fd],cancel,env=env)
                                completed=read(RUN/'completed.json');assert completed['steps']==10000
                                atomic(args.state/'complete.json',{'completed':completed,'time':time.time()})
                                return
                        else:reason='waiting_for_run_and_gpu7_locks'
                atomic(args.state/'waiting.json',{'reason':reason,'time':time.time(),'gpu_lock_held':False})
                for _ in range(60):
                    if cancel['signal'] is not None:raise InterruptedError('Queue cancelled')
                    time.sleep(1)
        except BaseException as error:
            atomic(args.state/'failed-stopped.json',{'error':repr(error),'time':time.time()});raise


if __name__=='__main__':main()
