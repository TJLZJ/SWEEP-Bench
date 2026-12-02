"""Auditable remote half of SWEEP's one-shot formal handoff (234 cells)."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from checkpoint_manifest import verify,content_id
from provenance import sha256,validate_resume,fingerprints
from queue_train import atomic,read,try_lock,ROOT as TRAIN_ROOT,RUN,PROTOCOL,EXPECTED

ROOT=Path(__file__).resolve().parents[2]
OUTPUT=Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05')
QUEUE=Path('/mnt/public/jzc/SWEEP-Bench/queues/train10000-gpu7-v1')
EXTRAS=('formal_remote.py','formal_monitor.py','queue_train.py','matrix.py','provenance.py')
FAILURES={'BOOT_FAIL','CANCELLED','DEADLINE','FAILED','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','REVOKED','SPECIAL_EXIT','TIMEOUT'}


def snapshot():
    from protocol import identity
    p=identity();assert p['protocol_id']==PROTOCOL
    return {'protocol':p,'orchestration':{name:sha256(ROOT/'scripts/pi05'/name) for name in EXTRAS}}


def validate_selection(events,best,run):
    expected=[100,200,*range(1000,10001,1000)]
    assert [e['step'] for e in events]==expected,'Missing, duplicate or unexpected validation event'
    for event in events:
        assert event['val_frames']==1392 and math.isfinite(event['val_loss']) and event['val_loss']>=0
        assert event['checkpoint']==str(run/str(event['step']))
    # Training updates only for strictly smaller loss: retain the earliest tie.
    selected=min(events,key=lambda e:e['val_loss'])
    assert best=={**selected,'checkpoint':str(run/f"best-step-{selected['step']}")},'Best is not the full validation minimum'


def training():
    failure=QUEUE/'failed-stopped.json'
    if failure.exists():raise RuntimeError('SWEEP training queue stopped: '+failure.read_text())
    if not (QUEUE/'complete.json').exists():return {'ready':False}
    assert read(QUEUE/'trainer-exit.json')['returncode']==0
    complete=read(QUEUE/'complete.json')['completed'];assert complete==read(RUN/'completed.json') and complete['steps']==10000
    meta=read(RUN/'run.json');assert all(meta.get(k)==v for k,v in EXPECTED.items()) and meta['requested_steps']==10000
    validate_resume(read(QUEUE/'contract.json')['run'],meta)
    current=fingerprints(ROOT,Path(meta['data']),meta['task'],meta['openpi_commit'])
    assert all(meta[k]==v for k,v in current.items())
    best=read(RUN/'best.json');assert best==complete['best']
    events=[x for x in map(json.loads,(RUN/'metrics.jsonl').read_text().splitlines()) if 'val_loss' in x]
    validate_selection(events,best,RUN)
    checkpoint=Path(best['checkpoint']);assert checkpoint.parent==RUN and checkpoint.name==f"best-step-{best['step']}"
    manifest=verify(checkpoint,full=True);assert manifest['training_step']==best['step']
    exported=read(checkpoint/'run.json');validate_resume(exported,meta)
    assert all(exported.get(k)==v for k,v in EXPECTED.items())
    assert exported['requested_steps'] in (100,200,10000) and exported['requested_steps']>=best['step']
    (checkpoint/'.exporting').touch(exist_ok=True)
    return {'ready':True,'completed_steps':10000,'checkpoint':str(checkpoint),'checkpoint_id':manifest['checkpoint_id'],
        'selected_step':best['step'],'validation_loss':best['val_loss'],'validation_frames':best['val_frames']}


def prepare(training_value,evaluation):
    assert snapshot()==evaluation
    target=OUTPUT/'checkpoints/formal'/training_value['checkpoint_id']
    verified=verify(target,full=True);assert verified['checkpoint_id']==training_value['checkpoint_id'] and verified['training_step']==training_value['selected_step']
    run=read(target/'run.json');assert all(run.get(k)==v for k,v in EXPECTED.items())
    from matrix import matrix
    token=content_id({'training':training_value,'evaluation':evaluation})[:16]
    out=OUTPUT/'formal'/token;out.mkdir(parents=True,exist_ok=True)
    m={'stage':'formal','protocol':evaluation['protocol'],'checkpoint_id':training_value['checkpoint_id'],
       'cells':matrix('formal',target),'total_episodes':11700}
    assert len(m['cells'])==234
    path=out/'matrix.json'
    if path.exists():assert read(path)==m
    else:atomic(path,m);path.chmod(0o444)
    c={'training':training_value,'evaluation':evaluation,'output':str(out),'matrix':str(path),'matrix_sha256':sha256(path),
       'checkpoint':str(target),'first_indices':[0],'remaining_indices':list(range(1,234)),'remaining_concurrency':4,
       'resource_limits':{'gpu_peak_fraction':.8,'gpu_min_free_mib':4096,'rss_peak_bytes':int(64*2**30*.8)}}
    contract=out/'contract.json'
    if contract.exists():assert read(contract)==c
    else:atomic(contract,c);contract.chmod(0o444)
    return {'path':str(contract),'sha256':sha256(contract),'output':str(out)}


def validate_contract(path,digest):
    assert sha256(path)==digest
    c=read(path);assert c['evaluation']==snapshot()
    assert sha256(Path(c['matrix']))==c['matrix_sha256']
    m=read(Path(c['matrix']));assert m['total_episodes']==11700 and len(m['cells'])==234
    assert m['checkpoint_id']==c['training']['checkpoint_id'] and m['protocol']==c['evaluation']['protocol']
    from matrix import matrix
    assert m['cells']==matrix('formal',c['checkpoint'])
    return c


def result_path(c,job,index):
    item=read(Path(c['matrix']))['cells'][index]
    return OUTPUT/'evaluations'/f"{job}_{index}-{item['mode']}-e{item['execute']}-s{item['seed']}-v{item['speed']}"/'episodes/results.json'


def verify_sync_trace(rows,episode,initial):
    """Rebuild the first formal cell's Sync E3/d2 targets from raw predictions."""
    import numpy as np
    from actions import physical_targets,controller_targets
    q=np.asarray(initial['state']['physics']['articulations']['panda_wristcam'][0][13:22],dtype=np.float32)
    hold=physical_targets(np.r_[q[:7],q[7]/.04]);step=0;request_id=0;first_success=None;pending=[]
    for row in rows:
        if row['event']=='request':
            assert not pending and row['request_id']==request_id and row['observation_step']==step and row['ready_step']==step+2
            raw=physical_targets(np.asarray(row['raw_action_chunk'],dtype=np.float32));assert raw.shape==(10,8)
            pending=[('wait',hold.copy())]*2+[('new',x) for x in raw[:3]];request_id+=1
        else:
            assert row['event']=='action' and pending
            source,target=pending.pop(0);step+=1
            assert row['request_id']==request_id-1 and row['step']==step and row['time_s']==step/20 and row['source']==source
            np.testing.assert_array_equal(np.asarray(row['absolute_target'],np.float32),target)
            np.testing.assert_array_equal(np.asarray(row['env_action'],np.float32),controller_targets(target)[None])
            hold=target.copy()
            if row['success'] and first_success is None:first_success=step
    assert step==episode['length'] and first_success==episode['first_success_length'] and episode['success']==(first_success is not None)
    return request_id


def resource_gate(resource,limits):
    assert resource['samples']>=2 and resource['sampled_gpu_peak_mib']<=resource['gpu_total_mib']*limits['gpu_peak_fraction']
    assert resource['gpu_total_mib']-resource['sampled_gpu_peak_mib']>=limits['gpu_min_free_mib']
    assert resource['sampled_process_tree_rss_peak_bytes']<=limits['rss_peak_bytes']


def first_gate(c,job):
    from pairing import load_cell,PAIRING_RULE
    from summarize import aggregate
    path=result_path(c,job,0);value=read(path);cfg=value['config'];episodes=value['episodes'];root=path.parent
    assert len(episodes)==50 and cfg['requested_episodes']==50
    assert cfg['protocol']==c['evaluation']['protocol'] and cfg['policy_identity']['checkpoint_id']==c['training']['checkpoint_id']
    assert cfg['policy_identity']['protocol_id']==PROTOCOL and cfg['policy_identity']['checkpoint']==c['checkpoint']
    assert cfg['task']==EXPECTED['task'] and cfg['inference_mode']=='sync' and cfg['replan_steps']==3 and cfg['speed']==.1 and cfg['seed']==10000
    assert cfg['background_scope']=='official_full_185' and cfg['pairing_rule']==PAIRING_RULE
    from sweep_bench.tasks.conveyor_base.placements import resolve_background_pool
    pool=[list(x) for x in resolve_background_pool('passing')]
    assert len(pool)==185 and cfg['background_pool']==pool
    assert cfg['process_schema']=='isolated_episode_workers_v1' and cfg['request_id_scope']=='episode_seed'
    assert len(cfg['worker_pids'])==len(set(cfg['worker_pids']))==50
    stats=read(root/'policy-stats.json');assert stats['errors']==0 and stats['resets']==50 and len(stats['initial_inputs'])==50
    assert stats['checkpoint']==cfg['policy_identity']['checkpoint'] and len(stats['latencies_s'])==stats['predictions']
    assert all(math.isfinite(x) and x>=0 for x in stats['latencies_s'])
    artifacts=load_cell(path,value,stats);assert len(artifacts)==50
    summary=aggregate([path],50);assert summary['paired_initial_states_verified'] is False
    initials={x['episode_seed']:x for x in map(json.loads,(root/'initial-states.jsonl').read_text().splitlines())}
    traces={s:[] for s in range(10000,10050)}
    for line in (root/'trace.jsonl').read_text().splitlines():
        row=json.loads(line);traces[row['episode_seed']].append(row)
    total_requests=0
    videos=sorted((root/'videos').glob('*.mp4'));assert len(videos)==50
    for index,(ep,video) in enumerate(zip(episodes,videos)):
        assert ep['worker_pid']==cfg['worker_pids'][index] and ep['background'] in pool
        assert video.name==f'episode_{index:04d}.mp4'
        stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,r_frame_rate','-of','json',str(video)],text=True))['streams'][0]
        assert int(stream['nb_read_frames'])==ep['length'] and stream['r_frame_rate']=='20/1'
        rows=traces[ep['episode_seed']];requests=[r for r in rows if r['event']=='request'];actions=[r for r in rows if r['event']=='action']
        assert verify_sync_trace(rows,ep,initials[ep['episode_seed']])==len(requests)
        total_requests+=len(requests)
        assert [r['request_id'] for r in requests]==list(range(len(requests))) and requests[0]['observation_step']==0
        assert requests[0]['input_image_sha256']==stats['initial_inputs'][index]['image_sha256']
        assert all(r['ready_step']==r['observation_step']+2 for r in requests)
        assert [r['step'] for r in actions]==list(range(1,ep['length']+1)) and all(r['time_s']==r['step']/20 for r in actions)
    assert total_requests==stats['predictions']
    resource=read(Path(c['output'])/'resources'/f'{job}_0'/'complete.json');limits=c['resource_limits']
    resource_gate(resource,limits)
    return {'status':'passed','episodes':50,'result':str(path),'background_pool_size':185,
        'observed_backgrounds':[list(v) for v in sorted({tuple(ep['background']) for ep in episodes})],
        'pairing_complete':False,'note':'Single formal cell; full six-condition pairing remains required in final11700 aggregate.',
        'resources':resource,'limits':limits,'summary':summary}


def submit_once(c,contract_path,digest,phase):
    state=Path(c['output'])/phase;state.mkdir(exist_ok=True)
    receipt=state/'submitted.json'
    if receipt.exists():return read(receipt)['job_id']
    intent=state/'submit-intent.json'
    assert not intent.exists(),'Ambiguous submit intent; never automatically resubmit'
    indices='0' if phase=='first' else '1-233%4'
    argv=['sbatch','--parsable','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time=04:00:00','--no-requeue',
        f'--job-name=sweep-formal-{Path(c["output"]).name}-{phase}',f'--array={indices}',
        '--output=/shared/public/%u/SWEEP-Bench/logs/%x-%A_%a.log',
        '--wrap',f'cd {ROOT} && {ROOT}/.venv/bin/python scripts/pi05/formal_monitor.py {contract_path} {digest}']
    atomic(intent,{'command':argv,'time':time.time()})
    job=subprocess.check_output(argv,text=True).strip().split(';')[0];assert job.isdecimal()
    atomic(receipt,{'job_id':job,'indices':[0] if phase=='first' else list(range(1,234))});return job


def wait_job(job,indices,cancel):
    expected={f'{job}_{i}' for i in indices};missing_since=None
    while True:
        if cancel['signal'] is not None:raise InterruptedError('Dispatcher cancelled')
        output=subprocess.check_output(['sacct','--array','-X','-n','-j',job,'--format=JobID%64,State%40,ExitCode','--parsable2'],text=True)
        rows={}
        for line in output.splitlines():
            parts=line.split('|')
            if len(parts)>=3 and parts[0] in expected:rows[parts[0]]=(parts[1].split()[0],parts[2])
        if any(s in FAILURES or (s=='COMPLETED' and code!='0:0') for s,code in rows.values()):raise RuntimeError(f'Failed formal job {job}: {rows}')
        if set(rows)==expected and all(v==('COMPLETED','0:0') for v in rows.values()):return rows
        queued=subprocess.check_output(['squeue','-h','-j',job,'-o','%i'],text=True).strip()
        if not queued:
            if missing_since is None:missing_since=time.monotonic()
            if time.monotonic()-missing_since>300:raise RuntimeError('Missing/unfinished accounting after300s: '+str(rows))
        else:missing_since=None
        for _ in range(10):
            if cancel['signal'] is not None:raise InterruptedError('Dispatcher cancelled')
            time.sleep(1)


def validate_summary_identity(summary,c):
    assert summary['checkpoint_id']==c['training']['checkpoint_id'] and summary['protocol_id']==PROTOCOL
    assert summary['paired_initial_states_verified'] is True and len(summary['cells'])==234


def dispatch(path,digest):
    assert os.environ.get('TMUX'),'Formal dispatch must run in tmux'
    c=validate_contract(path,digest);out=Path(c['output']);cancel={'signal':None};active=None
    def mark(signum,frame):cancel['signal']=signum
    signal.signal(signal.SIGTERM,mark);signal.signal(signal.SIGINT,mark)
    with try_lock(out/'dispatcher.lock') as lock:
        assert lock is not None
        if (out/'complete.json').exists():return
        assert not (out/'failed-stopped.json').exists(),'Previous failure; no automatic retry'
        try:
            # A valid copy has already been verified during prepare; recheck before any submit.
            manifest=verify(Path(c['checkpoint']),full=True);assert manifest['checkpoint_id']==c['training']['checkpoint_id']
            if cancel['signal'] is not None:raise InterruptedError('Cancelled before first submit')
            first=submit_once(c,path,digest,'first');active=first
            atomic(out/'first-accounting.json',wait_job(first,[0],cancel));active=None
            gate=first_gate(c,first);atomic(out/'first-cell-gate.json',gate)
            assert validate_contract(path,digest)==c
            if cancel['signal'] is not None:raise InterruptedError('Cancelled before remaining submit')
            remaining=submit_once(c,path,digest,'remaining');active=remaining
            atomic(out/'remaining-accounting.json',wait_job(remaining,range(1,234),cancel));active=None
            from summarize import aggregate
            paths=[result_path(c,first,0)]+[result_path(c,remaining,i) for i in range(1,234)]
            summary=aggregate(paths,50,'formal')
            validate_summary_identity(summary,c)
            atomic(out/'formal-summary.json',summary)
            with (out/'formal-summary.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(summary['cells'][0]));writer.writeheader();writer.writerows(summary['cells'])
            atomic(out/'complete.json',{'episodes':11700,'cells':234,'checkpoint_id':c['training']['checkpoint_id'],
                'protocol_id':PROTOCOL,'first_job':first,'remaining_job':remaining,'summary':str(out/'formal-summary.json')})
        except BaseException as error:
            if active:subprocess.run(['scancel',active],check=False)
            atomic(out/'failed-stopped.json',{'error':repr(error),'active_job':active,'time':time.time()});raise


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['training','snapshot','prepare','dispatch'])
    p.add_argument('--training');p.add_argument('--evaluation');p.add_argument('--contract',type=Path);p.add_argument('--digest');a=p.parse_args()
    if a.action=='training':value=training()
    elif a.action=='snapshot':value=snapshot()
    elif a.action=='prepare':value=prepare(json.loads(a.training),json.loads(a.evaluation))
    else:dispatch(a.contract,a.digest);value={'status':'dispatcher_finished'}
    print(json.dumps(value))


if __name__=='__main__':main()
