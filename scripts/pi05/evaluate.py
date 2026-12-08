"""Controlled d-step comparison using unchanged official SWEEP task semantics."""
import argparse
import dataclasses
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import urllib.request

import numpy as np
from PIL import Image
import sapien
import torch

from sweep_bench.data.frame_builder import SENSOR_COMPOSITE_LAYOUT,build_sensor_composite,resize_rgb_to_schema
from sweep_bench.evaluation import make_env
from sweep_bench.tasks.registry import build_randomization_config,get_task
from sweep_bench.collection import episode_provenance
from pairing import PAIRING_RULE
from render_identity import snapshot as render_snapshot
from schedule import ChunkSchedule
from actions import physical_targets,controller_targets
from protocol import identity as protocol_identity
from source_guard import check as check_sources
from transport_v2 import installed as installed_transport
from sweep_bench.tasks.conveyor_base.placements import resolve_background_pool


def plain(value):
    if isinstance(value,dict):return {str(k):plain(v) for k,v in sorted(value.items())}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    if hasattr(value,'detach'):return value.detach().cpu().tolist()
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    return value


def state_from_obs(obs):
    q=obs['agent']['qpos'][0].detach().cpu().numpy()
    return np.r_[q[:7],q[7]/.04].astype(np.float32)


def images_from_obs(obs):
    sensors=obs['sensor_data']
    rgb=lambda name:sensors[name]['rgb'][0].detach().cpu().numpy().astype(np.uint8)
    return {'fixed_cam':build_sensor_composite({name:rgb(name) for row in SENSOR_COMPOSITE_LAYOUT for name in row},224,224),
            'wrist_cam':resize_rgb_to_schema(rgb('wrist_camera'),224,224)}


def png(image):
    buffer=io.BytesIO();Image.fromarray(image).save(buffer,format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()


def env_action(target,device):
    return torch.as_tensor(controller_targets(target)[None],device=device)


def verify_gpu():
    uuid=str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    devices=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,pci.bus_id','--format=csv,noheader'],text=True)
    pci=[line.split(',')[1].strip().lower() for line in devices.splitlines()
         if line.split(',')[0].strip().removeprefix('GPU-')==uuid]
    assert len(pci)==1
    domain,bus,function=pci[0].split(':');expected=f'{domain[-4:]}:{bus}:{function}'
    assert sapien.Device('cuda:0').pci_string.lower()==expected
    os.environ['SWEEP_RENDER_DEVICE']='cuda:0'
    return expected


def video(path,frames):
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','224x224',
        '-r','20','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',str(path)],stdin=subprocess.PIPE)
    try:
        for frame in frames:proc.stdin.write(np.asarray(frame,dtype=np.uint8).tobytes())
        proc.stdin.close();assert proc.wait()==0
    except BaseException:
        proc.kill();proc.wait();raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--server-url',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['sync','async','rtc'],required=True);p.add_argument('--execute',type=int,required=True)
    p.add_argument('--task',default='ConveyorAxleSeat-v0');p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--episodes',type=int,default=20);p.add_argument('--speed',type=float,default=.25)
    p.add_argument('--backgrounds',choices=['table','passing'],default='table')
    a=p.parse_args();assert .1<=a.speed<=.4
    assert a.episodes==1,'Use evaluate_isolated.py for a multi-episode cell'
    pool=resolve_background_pool('passing') if a.backgrounds=='passing' else (('table',0),)
    if a.backgrounds=='passing':assert len(pool)==185
    a.output.mkdir(parents=True,exist_ok=False)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def rpc(path,data=None):
        req=urllib.request.Request(a.server_url+path,None if data is None else json.dumps(data).encode(),
                                   headers={'Content-Type':'application/json'})
        with opener.open(req,timeout=180) as response:return json.load(response)
    source_identity=check_sources('evaluate.py')
    protocol=protocol_identity()
    if os.environ.get('SWEEP_EVAL_PROTOCOL_ID'):assert protocol['protocol_id']==os.environ['SWEEP_EVAL_PROTOCOL_ID']
    identity=rpc('/info')
    assert identity['protocol_id']==protocol['protocol_id']
    if os.environ.get('SWEEP_CHECKPOINT_ID'):assert identity['checkpoint_id']==os.environ['SWEEP_CHECKPOINT_ID']
    assert identity['task']==a.task and identity['action_horizon']==10
    horizon=identity['action_horizon'];schedule=ChunkSchedule(horizon,a.execute,2,a.mode)
    torch.set_num_threads(4);pci=verify_gpu();rows=[];request_id=0
    (a.output/'videos').mkdir();(a.output/'initial-images').mkdir()
    config={'observation_transport':'cpu_owned_to_original_render_cuda_v1','source_identity':source_identity,'worker_process_schema':'single_episode_v1','worker_pid':os.getpid(),'pairing_rule':PAIRING_RULE,'protocol':protocol,'task':a.task,'action_horizon':horizon,'replan_steps':a.execute,'inference_mode':a.mode,
        'timing_protocol':'controlled_steps_v1','delay_steps':2,'control_frequency':20,'seed':a.seed,
        'speed':a.speed,'background_scope':('official_full_185' if a.backgrounds=='passing' else 'official_table_subset'),'background_pool':plain(pool),'policy_identity':identity,
        'platform_style':'box','requested_episodes':a.episodes}
    with installed_transport(pci,a.output):
        with (a.output/'trace.jsonl').open('w',buffering=1) as trace,(a.output/'initial-states.jsonl').open('w',buffering=1) as initials:
            for ep in range(a.episodes):
                seed=a.seed+ep;dr=build_randomization_config(get_task(a.task).env_cls,True);dr.speed_range=(a.speed,a.speed)
                # This worker owns exactly one official episode and then exits.
                env=make_env(a.task,'panda_wristcam',1,control_mode='pd_joint_pos',randomization=dr,
                             background_pool=pool,platform_style='box',early_fail=True)
                try:
                    obs,_=env.reset(seed=seed,options={'reconfigure':True});task=env.unwrapped
                    assert task.backend.render_device.pci_string.lower()==pci and task.control_freq==20
                    prompt=str(getattr(task,'episode_prompts',[task.prompt])[0])
                    initial_images=images_from_obs(obs)
                    initial={'render_identity':render_snapshot(task,obs),'official_provenance':plain(dataclasses.asdict(episode_provenance(task,0,reset_index=0,reconfigure_index=0,prompt=prompt))),'physics':plain(task.get_state_dict()),'prompt':prompt,'background':plain(task.background),
                             'belt_velocity':plain([b.velocity for b in task._velocity_belts]),
                             'initial_images_sha256':{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in initial_images.items()}}
                    for k,v in initial_images.items():Image.fromarray(v).save(a.output/'initial-images'/f'{seed}-{k}.png')
                    encoded=json.dumps(initial,sort_keys=True,allow_nan=False)
                    initial_hash=hashlib.sha256(encoded.encode()).hexdigest()
                    initials.write(json.dumps({'episode_seed':seed,'initial_state_sha256':initial_hash,'state':initial})+'\n')
                    rpc('/reset',{'episode_id':seed});schedule.reset();hold=physical_targets(state_from_obs(obs));frames=[];step=0;first=None;done=False
                    while not done:
                        images=images_from_obs(obs);state=state_from_obs(obs);prefix,end=schedule.prefix(hold)
                        request={'control_mode':'joint_pos','num_envs':1,'episode_id':seed,'request_id':request_id,
                            'observation_step':step,'inference_mode':a.mode,'delay_steps':2,'prefix_end':end,
                            'action_prefix':prefix.tolist(),'task_description':prompt,
                            'proprioception':{'joint_positions':[state[:7].tolist()],'gripper_state':[state[7:].tolist()]},
                            'images':{k:[png(v)] for k,v in images.items()}}
                        result=rpc('/predict',request);assert result['episode_id']==seed and result['request_id']==request_id
                        if step==0:assert result['input_image_sha256']==initial['initial_images_sha256']
                        trace.write(json.dumps({'event':'request','episode_seed':seed,'request_id':request_id,
                            'observation_step':step,'input_image_sha256':result['input_image_sha256'],'ready_step':step+2,'wall_latency_s':result['latency_s'],'raw_action_chunk':result['actions'][0]})+'\n')
                        chunk=physical_targets(result['actions'][0])
                        for source,target in schedule.cycle(chunk,hold):
                            # Sync holds the previous command while the moving world advances.
                            if target is not None:hold=np.asarray(target,dtype=np.float32)
                            action=env_action(hold,task.device)
                            obs,reward,terminated,truncated,info=env.step(action);step+=1
                            success=bool(info['success'][0].item())
                            if success and first is None:first=step
                            done=bool((terminated|truncated)[0].item())
                            frames.append(images_from_obs(obs)['fixed_cam'])
                            trace.write(json.dumps({'event':'action','episode_seed':seed,'request_id':request_id,'step':step,
                                'source':source,'absolute_target':hold.tolist(),'env_action':plain(action),
                                'time_s':step/20,'success':success})+'\n')
                            if done:break
                        request_id+=1
                        if step>10000:raise RuntimeError('Official environment did not terminate')
                    row={'episode':ep,'episode_seed':seed,'success':success,'length':step,
                         'first_success_length':first,'physical_duration_s':step/20,
                         'end_reason':'success' if success else ('timeout' if bool(truncated[0]) else 'failure'),
                         'initial_state_sha256':initial_hash,'prompt':prompt,'speed':a.speed,'background':plain(task.background)}
                    rows.append(row);video(a.output/'videos'/f'episode_{ep:04d}.mp4',frames)
                    result={'config':config,'episodes':rows,'metrics':{'total_episodes':len(rows)}}
                    tmp=a.output/'results.json.tmp';tmp.write_text(json.dumps(result,indent=2));tmp.replace(a.output/'results.json')
                    print(json.dumps(row),flush=True)
                finally:env.close()
    (a.output/'policy-stats.json').write_text(json.dumps(rpc('/stats'),indent=2))


if __name__=='__main__':main()
