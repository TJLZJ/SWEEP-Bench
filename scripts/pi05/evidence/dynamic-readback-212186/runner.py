"""Dynamic observation-transport compatibility, not policy or formal evaluation.

Two fresh processes, the same frozen 59-action input, no extra capture/get_obs.
Every returned frame is sampled with explicit timing-perturbation disclosure.
"""
import argparse
from contextlib import contextmanager
import faulthandler
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import textwrap
import types

import frames
import prefix_base as base
import readback
from probe import Probe,JsonlSink

HERE=Path(__file__).resolve().parent
REPO=base.REPO
OUTPUT_ROOT=Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/diagnostics/dynamic-readback-59-v1')
require=base.require
read=base.read
write=base.write
sha=frames.sha
ARMS=('cuda_original','cpu_owned_to_cuda')
WORKER_ENV={'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
    'MS_ASSET_DIR':'/shared/public/jianzhongchen/SWEEP-Bench/assets/maniskill',
    'XDG_CACHE_HOME':'/shared/public/jianzhongchen/SWEEP-Bench/assets/cache',
    'TORCH_HOME':'/shared/home/jianzhongchen/.cache/torch','TMPDIR':str(REPO/'.tmp'),
    'PYTHONPATH':str(REPO)+os.pathsep+str(REPO/'scripts/pi05')}


def allocation():
    job=base.slurm_gate()
    require(os.environ.get('PYTHONHASHSEED')=='0','Explicit new diagnostic hash seed required')
    return job


def validate_manifest(path,digest):
    require(Path(path).resolve()==HERE/'manifest.json' and sha(path)==digest,'Manifest drift')
    m=read(path)
    require(m['scope']=='dynamic_59_actions_full_typed_state_five_camera_rgbd' and m['diagnostic_only'],'Diagnostic scope drift')
    require(m['seed']==30028 and m['speed']==.125 and m['steps']==59 and m['frames_per_arm']==60,'Trajectory scope drift')
    for name,value in m['bundle_files'].items():
        p=(HERE/name).resolve();require(p.is_relative_to(HERE) and sha(p)==value,'Bundle drift: '+name)
    for name,value in m['source_files'].items():require(sha(name)==value,'Source drift: '+name)
    for name,value in m['original_artifacts'].items():require(sha(name)==value,'Original artifact drift: '+name)
    require({k:importlib.metadata.version(k) for k in m['versions']}==m['versions'],'Dependency version drift')
    sys.path.insert(0,str(REPO/'scripts/pi05'))
    from protocol import identity
    require(identity()==m['formal_protocol'],'Underlying formal source changed')
    trace=[json.loads(x) for x in (HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()]
    require(base.reconstruct(trace)==m['prefix'],'Recorded action prefix changed')
    require(set(m['expected_textures'])==set(m['expected_sensor_metadata'])==set(m['camera_identity']) and len(m['camera_identity'])==5,'Camera coverage changed')
    return m


def validate_original(function,target):
    path=Path(inspect.getsourcefile(function)).resolve()
    require(path==Path(target['file']).resolve() and sha(path)==target['file_sha256'],'Original method source file drift')
    source=textwrap.dedent(inspect.getsource(function))
    require(hashlib.sha256(source.encode()).hexdigest()==target['function_source_sha256'],'Original method body drift')


@contextmanager
def transport_overlay(camera_class,sensor_class,arm,m,device,pci,renderer_version,journal):
    require(arm in ARMS,'Unknown transport arm')
    original=camera_class.get_picture;capture=sensor_class.capture
    validate_original(original,m['targets']['get_picture']);validate_original(capture,m['targets']['capture'])
    def checked(camera,names):
        uid=camera.name
        require(type(uid) is str and uid in m['expected_textures'],'Unknown camera UID, no fallback')
        values=[names] if isinstance(names,str) else list(names)
        expected=m['expected_textures'][uid]
        require(set(values)==set(expected) and len(values)==len(expected),'Actual texture set drift')
        # Original order is passed through, never replaced by the manifest list.
        readback.check_camera(camera,device,pci,renderer_version,values,values)
        return uid,values
    def get_picture(camera,names):
        result=None
        try:
            uid,values=checked(camera,names)
            journal.emit('readback','enter',values,metadata={'camera':uid})
            if arm=='cuda_original':result=original(camera,names)
            else:
                result=readback.cpu_readback(camera,names,device=device,pci=pci,renderer_version=renderer_version,
                    expected_names=values,event=lambda op,event,texture:journal.emit(op,event,texture,metadata={'camera':uid}))
            journal.emit('readback','exit',values,metadata={'camera':uid})
            return result
        except BaseException as exc:
            journal.emit('readback','error',None,metadata={'error_type':type(exc).__name__});raise
        finally:camera=None;names=None;result=None
    def capture_sensor(sensor):
        try:
            camera=sensor.camera
            uid,_=checked(camera,m['expected_textures'].get(camera.name,()))
            journal.emit('capture','enter',None,metadata={'camera':uid})
            result=capture(sensor)
            journal.emit('capture','exit',None,metadata={'camera':uid})
            return result
        finally:sensor=None;camera=None
    # No dependency on task/env or the partially-built scene.sensors registry.
    with readback.replace_method(camera_class,'get_picture',get_picture,original):
        with readback.replace_method(sensor_class,'capture',capture_sensor,capture):yield
    require(camera_class.get_picture is original and sensor_class.capture is capture,'Overlay not restored')


class Journal:
    def __init__(self,path,arm,uuid):
        self.sink=JsonlSink(path);self.probe=Probe(self.sink,uuid,{'arm':arm,'seed':30028,'step':0,'phase':'construction'})
    def emit(self,stage,event,texture,metadata=None):
        previous=self.probe.context
        try:
            self.probe.context={**previous,**(metadata or {})}
            self.probe.emit(stage,event,texture)
        finally:self.probe.context=previous
    def phase(self,name,step):self.probe.context.update(phase=name,step=step)
    def close(self):self.sink.close()


def worker(manifest,digest,output,arm):
    job=allocation();m=validate_manifest(manifest,digest)
    require(arm in ARMS and output.resolve()==OUTPUT_ROOT/job/arm,'Worker output scope drift')
    stack=(output/f'{os.getpid()}.stack.log').open('x');journal=None;env=None
    faulthandler.enable(file=stack,all_threads=True);faulthandler.register(signal.SIGUSR1,file=stack,all_threads=True)
    write(output/f'{os.getpid()}.ready.json',{'pid':os.getpid(),'ppid':os.getppid()})
    try:
        ev=types.SimpleNamespace(**runpy.run_path(str(REPO/'scripts/pi05/evaluate.py'),run_name='dynamic_transport_evaluator'))
        from mani_skill.utils.structs.render_camera import RenderCamera
        from mani_skill.sensors.camera import Camera
        from mani_skill.render import SAPIEN_RENDER_SYSTEM
        from pairing import load_png
        ev.torch.set_num_threads(4);pci=ev.verify_gpu();device=ev.torch.device('cuda:0')
        uuid=str(ev.torch.cuda.get_device_properties(0).uuid)
        write(output/'gpu.json',{'uuid':uuid,'pci':pci,'render_tensor_device':str(device),'hashseed':os.environ.get('PYTHONHASHSEED')})
        journal=Journal(output/'transport-events.jsonl',arm,uuid)
        with transport_overlay(RenderCamera,Camera,arm,m,device,pci,SAPIEN_RENDER_SYSTEM,journal):
            try:
                pool=ev.resolve_background_pool('passing');require(len(pool)==185,'Background pool drift')
                dr=ev.build_randomization_config(ev.get_task('ConveyorAxleSeat-v0').env_cls,True);dr.speed_range=(.125,.125)
                env=ev.make_env('ConveyorAxleSeat-v0','panda_wristcam',1,control_mode='pd_joint_pos',randomization=dr,background_pool=pool,platform_style='box',early_fail=True)
                journal.phase('reset',0);obs,_=env.reset(seed=30028,options={'reconfigure':True});task=env.unwrapped
                require(task.num_envs==1 and task.control_freq==20 and not task.scene.gpu_sim_enabled,'Task branch drift')
                require(set(task.scene.sensors)==set(m['expected_textures']),'Registered sensor coverage drift')
                flags={k:bool(getattr(task.obs_mode_struct.visual,k)) for k in m['observation_flags']}
                require(flags==m['observation_flags'],'Observation modality flags drift')
                prompt=str(getattr(task,'episode_prompts',[task.prompt])[0]);images=ev.images_from_obs(obs)
                initial={'render_identity':ev.render_snapshot(task,obs),'official_provenance':ev.plain(ev.dataclasses.asdict(ev.episode_provenance(task,0,reset_index=0,reconfigure_index=0,prompt=prompt))),
                    'physics':ev.plain(task.get_state_dict()),'prompt':prompt,'background':ev.plain(task.background),
                    'belt_velocity':ev.plain([b.velocity for b in task._velocity_belts]),'initial_images_sha256':{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in images.items()}}
                reference=read(HERE/'failure-211976_33/initial-states.jsonl')
                old_images={k:load_png(HERE/'failure-211976_33/initial-images'/f'30028-{k}.png',reference['state']['initial_images_sha256'][k]) for k in images}
                base.initial_gate(initial,reference,images,old_images)
                require(initial['render_identity']['cameras']==m['camera_identity'],'Camera/shader identity drift')
                write(output/'initial-gate.json',{'passed':True,'rgb_exact':True,'state_sha256':base.state_sha(initial)})
                journal.phase('snapshot',0);snapshots=[frames.snapshot(output,0,task,obs,m['expected_sensor_metadata'])]
                hold=ev.physical_targets(ev.state_from_obs(obs));require(hold.tolist()==m['prefix'][0]['absolute_target'],'Initial hold changed')
                requests={x['request_id']:x for x in (json.loads(line) for line in (HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()) if x['event']=='request'}
                request_id=None;observations=[];policy_frames=[]
                with (output/'progress.jsonl').open('x',buffering=1) as trace,(output/'request-observations.jsonl').open('x',buffering=1) as request_log:
                    for row in m['prefix']:
                        if row['request_id']!=request_id:
                            request_id=row['request_id'];journal.phase('request_input',row['step']-1)
                            images=ev.images_from_obs(obs);state=ev.state_from_obs(obs)
                            encoded_images={k:[ev.png(v)] for k,v in images.items()}
                            observation={'request_id':request_id,'step':row['step']-1,'rgb_sha256':{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in images.items()},'proprio':state.tolist()}
                            observation['original_rgb_comparison']=base.compare_request_rgb(requests[request_id],observation['rgb_sha256'])
                            observations.append(observation);request_log.write(json.dumps(observation)+'\n');request_log.flush()
                        journal.phase('env_step',row['step']);journal.emit('env_step','enter',None)
                        action=ev.env_action(ev.np.asarray(row['absolute_target'],dtype=ev.np.float32),task.device)
                        obs,reward,terminated,truncated,info=env.step(action)
                        journal.emit('env_step','exit',None)
                        success=bool(info['success'][0].item());done=bool((terminated|truncated)[0].item())
                        journal.phase('poststep_policy_rgb',row['step']);policy_frames.append(ev.images_from_obs(obs)['fixed_cam'])
                        require(ev.plain(action)==row['env_action'],'Executed action differs')
                        if row['step']<59:require(not done and not success,'Replay ended before original returned prefix')
                        # New sampling is placed after original policy RGB/scalar reads.
                        journal.phase('snapshot',row['step']);entry=frames.snapshot(output,row['step'],task,obs,m['expected_sensor_metadata']);snapshots.append(entry)
                        trace.write(json.dumps({**row,'success':success,'done':done,'fixed_camera_rgb_sha256':hashlib.sha256(policy_frames[-1].tobytes()).hexdigest(),'snapshot':entry})+'\n');trace.flush()
                require([x['step'] for x in snapshots]==list(range(60)),'Incomplete frame coverage')
                write(output/'request-inputs.json',observations)
                write(output/'result.json',{'diagnostic_only':True,'arm':arm,'steps':59,'snapshots':snapshots,'initial_gate':True,
                    'original_rgb_comparison':base.request_coverage([x['original_rgb_comparison'] for x in observations]),
                    'original_returned_actions':58,'unreturned_action_reconstructed':59,'policy_loaded':False,'formal_result':False,
                    'full_original_history_verified':False,'root_cause_fixed':False,'wall_latency_comparable':False})
            finally:
                if env is not None:journal.phase('close',59);env.close()
    finally:
        if journal is not None:journal.close()
        faulthandler.unregister(signal.SIGUSR1);faulthandler.disable();stack.close()


def collect(output,codes,m):
    result={'diagnostic_only':True,'codes':codes,'passed':False,'root_cause_fixed':False,'formal_result':False,'full_original_history_verified':False,'wall_latency_comparable':False}
    if codes!={arm:0 for arm in ARMS}:
        result['interpretation']='failed_or_incomplete';return result
    arms={arm:read(output/arm/'result.json') for arm in ARMS}
    traces={arm:[json.loads(x) for x in (output/arm/'progress.jsonl').read_text().splitlines()] for arm in ARMS}
    requests={arm:read(output/arm/'request-inputs.json') for arm in ARMS}
    events={arm:[json.loads(x) for x in (output/arm/'transport-events.jsonl').read_text().splitlines()] for arm in ARMS}
    gpu={arm:read(output/arm/'gpu.json') for arm in ARMS}
    require(gpu[ARMS[0]]==gpu[ARMS[1]] and gpu[ARMS[0]]['hashseed']=='0','A/B allocated GPU or hashseed differs')
    require(all(gpu[ARMS[0]][k] for k in ('uuid','pci','render_tensor_device')),'Missing GPU binding')
    reference=read(HERE/'failure-211976_33/initial-states.jsonl')
    original_requests={q['request_id']:q for q in (json.loads(x) for x in (HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()) if q['event']=='request'}
    schedules={};captures={}
    for arm in ARMS:
        require(arms[arm]['steps']==59 and [x['step'] for x in traces[arm]]==list(range(1,60)),'Missing returned action')
        require([x['step'] for x in arms[arm]['snapshots']]==list(range(60)),'Missing sampled frame')
        require([x['original_action_returned'] for x in traces[arm]]==[True]*58+[False],'Original-return labels changed')
        require([x['request_id'] for x in requests[arm]]==list(range(6)) and [x['step'] for x in requests[arm]]==list(range(0,60,10)),'Request boundaries changed')
        for row,command in zip(traces[arm],m['prefix']):require(all(row[k]==v for k,v in command.items()),'Returned action differs from frozen prefix')
        for observation in requests[arm]:
            require(observation['original_rgb_comparison']==base.compare_request_rgb(original_requests[observation['request_id']],observation['rgb_sha256']),'Original coverage not independently reproducible')
        coverage=base.request_coverage([x['original_rgb_comparison'] for x in requests[arm]])
        require(arms[arm]['original_rgb_comparison']==coverage,'Coverage summary differs')
        gate=read(output/arm/'initial-gate.json');require(gate['passed'] is True and gate['rgb_exact'] is True and gate['state_sha256']==reference['initial_state_sha256'],'Initial gate not bound to reference')
        require(all(row['snapshot']==arms[arm]['snapshots'][row['step']] for row in traces[arm]),'Progress snapshot/result route mismatch')
        schedules[arm]=[(x['phase'],x['step'],x.get('camera'),x['texture']) for x in events[arm] if x['stage']=='readback' and x['event']=='enter']
        captures[arm]=[(x['phase'],x['step'],x.get('camera')) for x in events[arm] if x['stage']=='capture' and x['event']=='enter']
        require(len(schedules[arm])==305 and len(captures[arm])==305,'Expected only original constructor/reset/59-step captures and reads')
        require([x['sequence'] for x in events[arm]]==list(range(len(events[arm]))),'Marker sequence drift')
        require(all(x['arm']==arm and x['seed']==30028 and x['gpu_uuid']==gpu[arm]['uuid'] for x in events[arm]),'Marker identity drift')
        stack=[]
        for event in events[arm]:
            if event['stage'] not in ('capture','readback','env_step'):continue
            key=(event['stage'],event['phase'],event['step'],event.get('camera'),event['texture'])
            if event['event']=='enter':stack.append(key)
            else:require(event['event']=='exit' and stack and stack.pop()==key,'Unpaired nested marker')
        require(not stack,'Open call boundary')
        require([(x['phase'],x['step']) for x in events[arm] if x['stage']=='env_step' and x['event']=='enter']==[('env_step',i) for i in range(1,60)],'Physics-step marker coverage drift')
        for phase,step in [('construction',0),('reset',0)]+[('env_step',i) for i in range(1,60)]:
            selected=[x for x in captures[arm] if x[:2]==(phase,step)]
            require(len(selected)==5 and {x[2] for x in selected}==set(m['expected_textures']),'Capture phase coverage drift')
            reads=[x for x in schedules[arm] if x[:2]==(phase,step)]
            require([x[2] for x in reads]==[x[2] for x in selected],'Camera read/capture order differs')
            for _,_,uid,names in reads:require(len(names)==len(m['expected_textures'][uid]) and set(names)==set(m['expected_textures'][uid]),'Texture scope drift')
        for entry in arms[arm]['snapshots']:
            record,_,_=frames.load_frame(output/arm,entry)
            require(set(record['sensors'])==set(m['expected_sensor_metadata']),'Stored camera scope drift')
            for uid,metadata in m['expected_sensor_metadata'].items():
                require(set(record['sensors'][uid])==set(metadata),'Stored modality scope drift')
                for name,expected in metadata.items():require(record['sensors'][uid][name]['metadata']==expected,'Stored metadata differs from contract')
        require(not any(x['event']=='error' for x in events[arm]),'Error in transport journal')
    paired=[frames.compare(output/ARMS[0],a,output/ARMS[1],b) for a,b in zip(arms[ARMS[0]]['snapshots'],arms[ARMS[1]]['snapshots'])]
    action_rows={arm:[{k:v for k,v in x.items() if k!='snapshot'} for x in traces[arm]] for arm in ARMS}
    result.update(gpu=gpu,frame_comparisons=paired,all_60_physics_and_full_rgbd_exact=all(x['passed'] for x in paired),
        action_results_exact=action_rows[ARMS[0]]==action_rows[ARMS[1]],request_inputs_exact=requests[ARMS[0]]==requests[ARMS[1]],
        actual_capture_and_texture_order_exact=schedules[ARMS[0]]==schedules[ARMS[1]] and captures[ARMS[0]]==captures[ARMS[1]],
        original_rgb_comparison={arm:arms[arm]['original_rgb_comparison'] for arm in ARMS})
    result['passed']=all(result[k] for k in ('all_60_physics_and_full_rgbd_exact','action_results_exact','request_inputs_exact','actual_capture_and_texture_order_exact')) and all(x['mismatched_requests']==0 for x in result['original_rgb_comparison'].values())
    result['interpretation']='fixed_trajectory_transport_compatible_limited_original_coverage' if result['passed'] else 'compatibility_failed'
    return result


def run(manifest,digest,review_sha):
    job=allocation();m=validate_manifest(manifest,digest)
    require(sha(HERE/'review.json')==review_sha,'Review digest drift')
    review=read(HERE/'review.json');require(review['status']=='passed' and review['manifest_sha256']==digest,'Not reviewed')
    output=OUTPUT_ROOT/job;output.mkdir(parents=True,exist_ok=False)
    write(output/'identity.json',{'diagnostic_only':True,'job':job,'node':os.uname().nodename,'manifest_sha256':digest,'review_sha256':review_sha,'worker_environment':WORKER_ENV,'raw_reliability_or_policy_test':False})
    cancel={'signal':None};codes={}
    def stop(sig,frame):cancel['signal']=sig
    handlers={s:signal.signal(s,stop) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        for arm in ARMS:
            if cancel['signal'] is not None:break
            directory=output/arm;directory.mkdir()
            codes[arm]=base.supervise([sys.executable,str(HERE/'runner.py'),'worker','--manifest',str(manifest),'--digest',digest,'--output',str(directory),'--arm',arm],directory,cancel,env={**os.environ,**WORKER_ENV},allow_native=False)
        comparison=collect(output,codes,m);write(output/'comparison.json',comparison)
        return 0 if comparison['passed'] else 1
    finally:
        for s,handler in handlers.items():signal.signal(s,handler)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','worker']);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--digest',required=True);p.add_argument('--review-sha');p.add_argument('--output',type=Path);p.add_argument('--arm',choices=ARMS);a=p.parse_args()
    if a.action=='run':raise SystemExit(run(a.manifest,a.digest,a.review_sha))
    worker(a.manifest,a.digest,a.output,a.arm)
