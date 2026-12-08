"""One native simulator process per episode, with one persistent model server."""
import argparse
import json
import os
import signal
import time
from pathlib import Path
import subprocess
import sys

from pairing import PAIRING_RULE,load_cell
from source_guard import check as check_sources,child_environment

PROCESS_SCHEMA='isolated_episode_workers_v1'


def atomic_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def cancellation_flag():
    state={'signal':None}
    # Defer the exception until Popen has returned, so cancellation cannot lose a child handle.
    def mark(signum,frame):state['signal']=signum
    signal.signal(signal.SIGTERM,mark);signal.signal(signal.SIGINT,mark)
    return state


def stop_worker(proc,grace=3.):
    def send(sig):
        try:os.killpg(proc.pid,sig)
        except ProcessLookupError:pass
    def alive():
        try:os.killpg(proc.pid,0);return True
        except ProcessLookupError:return False
    send(signal.SIGTERM)
    deadline=time.monotonic()+grace
    while alive() and time.monotonic()<deadline:
        proc.poll();time.sleep(.05)
    if alive():send(signal.SIGKILL)
    proc.wait(timeout=3)


def run_worker(command,log,cancel,grace=3.):
    if cancel['signal'] is not None:raise InterruptedError(f"Driver cancelled by signal {cancel['signal']}")
    proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=child_environment())
    try:
        while True:
            if cancel['signal'] is not None:raise InterruptedError(f"Driver cancelled by signal {cancel['signal']}")
            try:return proc.pid,proc.wait(timeout=.2)
            except subprocess.TimeoutExpired:pass
    finally:stop_worker(proc,grace)


def stable_config(config):
    return {k:v for k,v in config.items() if k not in ('seed','requested_episodes','worker_pid')}


def read_child(root,index,seed,pid,previous_config,previous_stats):
    path=root/'results.json';value=json.loads(path.read_text());c=value['config'];eps=value['episodes']
    assert c['worker_process_schema']=='single_episode_v1' and c['worker_pid']==pid
    assert c['requested_episodes']==1 and c['seed']==seed
    assert len(eps)==1 and eps[0]['episode']==0 and eps[0]['episode_seed']==seed
    if previous_config is not None:assert stable_config(c)==stable_config(previous_config),'Worker experiment identity changed'
    stats=json.loads((root/'policy-stats.json').read_text())
    assert stats['errors']==0 and stats['resets']==index+1
    assert stats['checkpoint']==c['policy_identity']['checkpoint']
    assert len(stats['initial_inputs'])==index+1 and len(stats['latencies_s'])==stats['predictions']
    old_predictions=0 if previous_stats is None else previous_stats['predictions']
    if previous_stats is not None:
        assert stats['initial_inputs'][:-1]==previous_stats['initial_inputs']
        assert stats['latencies_s'][:old_predictions]==previous_stats['latencies_s']
    load_cell(path,value,{'initial_inputs':[stats['initial_inputs'][-1]]})
    from transport_v2 import validate_receipt
    validate_receipt(root,eps[0]['length'])
    trace=[json.loads(line) for line in (root/'trace.jsonl').read_text().splitlines()]
    assert all(row['episode_seed']==seed for row in trace)
    requests=[x for x in trace if x['event']=='request'];actions=[x for x in trace if x['event']=='action']
    assert requests and len(requests)==stats['predictions']-old_predictions
    assert [x['request_id'] for x in requests]==list(range(len(requests)))
    assert requests[0]['observation_step']==0
    assert requests[0]['input_image_sha256']==stats['initial_inputs'][-1]['image_sha256']
    assert all(x['ready_step']-x['observation_step']==2 for x in requests)
    assert [x['step'] for x in actions]==list(range(1,eps[0]['length']+1))
    assert all(x['time_s']==x['step']/20 for x in actions)
    videos=list((root/'videos').glob('*.mp4'))
    assert len(videos)==1 and videos[0].name=='episode_0000.mp4' and videos[0].stat().st_size>0
    return value,stats,trace


class CellWriter:
    def __init__(self,output,seed,episodes,expected_config=None):
        self.output,self.seed,self.expected=output,seed,episodes
        output.mkdir(parents=True,exist_ok=False)
        for name in ('workers','videos','initial-images'):(output/name).mkdir()
        self.config=None;self.stats=None;self.rows=[];self.pids=[];self.expected_config=expected_config or {}
    def add(self,worker,pid):
        index=len(self.rows);seed=self.seed+index
        assert index<self.expected and pid not in self.pids
        value,stats,trace=read_child(worker,index,seed,pid,self.config,self.stats)
        c=value['config']
        assert all(c.get(k)==v for k,v in self.expected_config.items()),'Worker differs from requested cell'
        # Link immutable completed artifacts before publishing progress.
        os.link(worker/'videos/episode_0000.mp4',self.output/'videos'/f'episode_{index:04d}.mp4')
        for image in (worker/'initial-images').glob('*.png'):os.link(image,self.output/'initial-images'/image.name)
        with (self.output/'initial-states.jsonl').open('a') as f:f.write((worker/'initial-states.jsonl').read_text())
        with (self.output/'trace.jsonl').open('a') as f:
            for row in trace:f.write(json.dumps({**row,'episode':index,'worker_pid':pid})+'\n')
        self.config,self.stats=c,stats;self.pids.append(pid)
        self.rows.append({**value['episodes'][0],'episode':index,'worker_pid':pid})
        atomic_json(self.output/'progress.json',{'completed_episodes':len(self.rows),'requested_episodes':self.expected,
            'episodes':self.rows,'worker_pids':self.pids,'complete':False})
    def finish(self):
        assert len(self.rows)==self.expected and self.config is not None
        config={**self.config,'seed':self.seed,'requested_episodes':self.expected,'process_schema':PROCESS_SCHEMA,
                'worker_pids':self.pids,'request_id_scope':'episode_seed'}
        del config['worker_pid']
        # These are the FINAL cumulative counters from one model server, never a sum of child snapshots.
        atomic_json(self.output/'policy-stats.json',self.stats)
        result={'config':config,'episodes':self.rows,'metrics':{'total_episodes':len(self.rows)}}
        atomic_json(self.output/'results.json',result)
        atomic_json(self.output/'progress.json',{'completed_episodes':len(self.rows),'requested_episodes':self.expected,
            'worker_pids':self.pids,'complete':True})
        return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--server-url',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['sync','async','rtc'],required=True);p.add_argument('--execute',type=int,required=True)
    p.add_argument('--task',default='ConveyorAxleSeat-v0');p.add_argument('--seed',type=int,default=10000)
    p.add_argument('--episodes',type=int,required=True);p.add_argument('--speed',type=float,default=.25)
    p.add_argument('--backgrounds',choices=['table','passing'],default='table');a=p.parse_args();assert a.episodes>0
    source_identity=check_sources("evaluate_isolated.py")
    cancel=cancellation_flag()
    expected={'task':a.task,'inference_mode':a.mode,'replan_steps':a.execute,'speed':a.speed,
        'background_scope':'official_full_185' if a.backgrounds=='passing' else 'official_table_subset',
        'control_frequency':20,'delay_steps':2,'action_horizon':10,'timing_protocol':'controlled_steps_v1',
        'platform_style':'box','pairing_rule':PAIRING_RULE}
    writer=CellWriter(a.output,a.seed,a.episodes,expected);entry=Path(__file__).with_name('evaluate.py')
    atomic_json(a.output/'driver-source.json',source_identity)
    try:
        for index in range(a.episodes):
            worker=a.output/'workers'/f'episode_{index:04d}'
            command=[sys.executable,str(entry),'--server-url',a.server_url,'--output',str(worker),
                '--mode',a.mode,'--execute',str(a.execute),'--task',a.task,'--seed',str(a.seed+index),
                '--episodes','1','--speed',str(a.speed),'--backgrounds',a.backgrounds]
            with (a.output/'workers'/f'episode_{index:04d}.log').open('w') as log:
                pid,code=run_worker(command,log,cancel)
            if code:raise RuntimeError(f'Worker episode {index} PID {pid} failed with exit {code}; see {log.name}')
            if cancel['signal'] is not None:raise InterruptedError(f"Driver cancelled by signal {cancel['signal']}")
            writer.add(worker,pid)
            print(json.dumps({'completed_episodes':index+1,'seed':a.seed+index,'worker_pid':pid}),flush=True)
        if cancel['signal'] is not None:raise InterruptedError(f"Driver cancelled by signal {cancel['signal']}")
        writer.finish()
    except BaseException as error:
        atomic_json(a.output/'failure.json',{'error':str(error),'completed_episodes':len(writer.rows),
            'requested_episodes':a.episodes,'complete':False})
        raise


if __name__=='__main__':main()
