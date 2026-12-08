"""Real worker loop, real trace/PNG/SDK transforms, CPU simulator substitutes.

Only allocation/source gates and native backend are substituted. No GPU, SAPIEN
import, extra production hook, or copied worker loop. Native behavior untested.
"""
import ast,copy,json,os,tempfile,types,unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock
from dataclasses import dataclass,field
from typing import Any,Callable
import numpy as np
import torch
import runner as r
from actions import physical_targets,controller_targets
from pairing import load_png

HERE=Path(__file__).parent
PACKAGES=r.REPO/'.venv/lib/python3.12/site-packages'
def plain(v):
    if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [plain(x) for x in v]
    if isinstance(v,(np.ndarray,torch.Tensor)):return v.tolist()
    return v

def sdk_functions():
    """Execute just source-bound pure transform/get_obs AST, never SDK imports."""
    candidate=r.read(HERE/'candidate-manifest.json')
    paths=[PACKAGES/'mani_skill/render/shaders.py',PACKAGES/'mani_skill/sensors/camera.py']
    for p in paths:assert r.sha(p)==candidate['source_files'][str(p)]
    shaders=ast.parse(paths[0].read_text())
    names={'ShaderConfig','default_position_texture_transform','rt_texture_transforms','rt_texture_names','PREBUILT_SHADER_CONFIGS'}
    body=[n for n in shaders.body if getattr(n,'name',None) in names or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets)]
    ns=dict(torch=torch,dataclass=dataclass,field=field,Any=Any,Callable=Callable)
    exec(compile(ast.Module(body=body,type_ignores=[]),str(paths[0]),'exec'),ns)
    camera=next(n for n in ast.parse(paths[1].read_text()).body if isinstance(n,ast.ClassDef) and n.name=='Camera')
    body=[n for n in camera.body if isinstance(n,ast.FunctionDef) and n.name in ('capture','get_obs')]
    exec(compile(ast.Module(body=body,type_ignores=[]),str(paths[1]),'exec'),ns)
    return ns

class WorkerTests(unittest.TestCase):
    def run_worker(self,output,arm,failure=None):
        original=r.read(HERE/'failure-211976_33/initial-states.jsonl')['state']
        prefix=r.base.reconstruct([json.loads(x) for x in (HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()])
        candidate=r.read(HERE/'candidate-manifest.json');sdk=sdk_functions()
        expected=copy.deepcopy(r.read(HERE/'expected-sensor-metadata.json'))
        for values in expected.values():
            for item in values.values():item['device']='cpu'
        m={**candidate,'prefix':prefix,'expected_sensor_metadata':expected,'targets':{'get_picture':{},'capture':{}}}
        images={k:load_png(HERE/'failure-211976_33/initial-images'/f'30028-{k}.png',v) for k,v in original['initial_images_sha256'].items()}
        if failure=='initial':images['fixed_cam']=images['fixed_cam'].copy();images['fixed_cam'].flat[0]^=1
        counters={'step':0,'close':False,'capture':0,'get_picture':0,'read_images':[],'read_state':[],'encoded':0}
        class Native:
            def __init__(self,uid):self.uid=uid;self.buffers={}
            def get_picture(self,name):
                size=128 if self.uid=='hand_camera' else 224
                dtype=np.uint8 if self.uid=='hand_camera' and name=='Color' else np.int16 if self.uid=='hand_camera' else np.float32
                if name not in self.buffers:self.buffers[name]=np.empty((size,size,4),dtype=dtype)
                a=self.buffers[name];a.fill(counters['step']+1 if dtype!=np.float32 else (counters['step']+1)/1000)
                return a
        class RenderCamera:
            def __init__(self,uid):self.name=uid;self._render_cameras=[Native(uid)]
            def take_picture(self):counters['capture']+=1
            def get_picture(self,names):
                counters['get_picture']+=1
                return [torch.from_numpy(self._render_cameras[0].get_picture(n).copy(order='C'))[None,...] for n in names]
        class Camera:
            capture=sdk['capture'];get_obs=sdk['get_obs']
            def __init__(self,uid):
                self.camera=RenderCamera(uid)
                self.config=types.SimpleNamespace(shader_config=sdk['PREBUILT_SHADER_CONFIGS']['minimal' if uid=='hand_camera' else 'default'])
        orig_get=RenderCamera.get_picture;orig_capture=Camera.capture
        sensors={uid:Camera(uid) for uid in candidate['camera_identity']}
        physics=copy.deepcopy(original['physics'])
        # Preserve exact JSON value initially, but record true typed numeric arrays.
        def typed(v):
            if isinstance(v,dict):return {k:typed(x) for k,x in v.items()}
            if isinstance(v,list):return np.asarray(v,dtype=np.float64)
            return v
        physics=typed(physics)
        def get_state():
            state=copy.deepcopy(physics)
            def advance(v):
                if isinstance(v,dict):
                    for x in v.values():advance(x)
                elif isinstance(v,np.ndarray):v.flat[0]+=counters['step']/1000
            advance(state);return state
        task=types.SimpleNamespace(scene=types.SimpleNamespace(sensors=sensors,gpu_sim_enabled=False),num_envs=1,control_freq=20,
            obs_mode_struct=types.SimpleNamespace(visual=types.SimpleNamespace(**candidate['observation_flags'])),
            episode_prompts=[original['prompt']],prompt=original['prompt'],background=original['background'],device='cpu',
            _velocity_belts=[types.SimpleNamespace(velocity=x) for x in original['belt_velocity']],get_state_dict=get_state)
        def observation():
            for sensor in sensors.values():sensor.capture()
            result={'step':counters['step'],'sensor_data':{uid:s.get_obs(**candidate['observation_flags']) for uid,s in sensors.items()}}
            if failure=='reset_missing' and counters['step']==0 and counters['capture']>5:del result['sensor_data']['head_camera']['depth']
            if failure=='step_missing' and counters['step']==10:del result['sensor_data']['hand_camera']['rgb']
            return result
        class Env:
            unwrapped=task
            def reset(self,seed,options):
                assert seed==30028 and options=={'reconfigure':True}
                if failure=='reset_raise':raise RuntimeError('reset failure')
                return observation(),{}
            def step(self,action):
                np.testing.assert_array_equal(action,np.asarray(prefix[counters['step']]['env_action'],dtype=np.float32))
                counters['step']+=1
                if failure=='step_raise' and counters['step']==2:raise RuntimeError('step failure')
                return observation(),torch.zeros(1),torch.tensor([False]),torch.tensor([False]),{'success':torch.tensor([False])}
            def close(self):
                counters['close']=True
                if failure=='close_raise':raise RuntimeError('close failure')
        def make(*args,**kw):
            if failure=='unknown_camera':sensors['head_camera'].camera.name='unknown'
            observation()
            if failure=='constructor':raise RuntimeError('constructor failure')
            return Env()
        def image_read(obs):counters['read_images'].append(obs['step']);return images
        def state_read(obs):counters['read_state'].append(obs['step']);return np.asarray(prefix[0]['absolute_target'],dtype=np.float32)
        def png(v):counters['encoded']+=1;return 'CPU-only-png'
        ev=dict(torch=types.SimpleNamespace(set_num_threads=torch.set_num_threads,device=lambda _:torch.device('cpu'),cuda=types.SimpleNamespace(get_device_properties=lambda _:types.SimpleNamespace(uuid='GPU-CPU-test'))),
            np=np,verify_gpu=lambda:'cpu-test',resolve_background_pool=lambda _:tuple(range(185)),build_randomization_config=lambda *a:types.SimpleNamespace(),get_task=lambda _:types.SimpleNamespace(env_cls='test'),
            make_env=make,images_from_obs=image_read,state_from_obs=state_read,physical_targets=physical_targets,env_action=lambda value,device:controller_targets(value)[None],plain=plain,
            render_snapshot=lambda *a:copy.deepcopy(original['render_identity']),episode_provenance=lambda *a,**kw:copy.deepcopy(original['official_provenance']),dataclasses=types.SimpleNamespace(asdict=lambda x:x),png=png)
        modules={name:types.ModuleType(name) for name in ('mani_skill','mani_skill.render','mani_skill.utils','mani_skill.utils.structs','mani_skill.utils.structs.render_camera','mani_skill.sensors','mani_skill.sensors.camera')}
        modules['mani_skill.render'].SAPIEN_RENDER_SYSTEM='3.0';modules['mani_skill.utils.structs.render_camera'].RenderCamera=RenderCamera;modules['mani_skill.sensors.camera'].Camera=Camera
        output.mkdir(parents=True)
        def cpu_check(camera,device,pci,version,names,expected_names):
            self.assertEqual(device,torch.device('cpu'));self.assertEqual(list(names),list(expected_names));return list(names)
        with ExitStack() as st:
            for item in [mock.patch.dict(os.environ,{'PYTHONHASHSEED':'0'}),mock.patch.object(r,'OUTPUT_ROOT',output.parent.parent),mock.patch.object(r,'allocation',return_value='123'),mock.patch.object(r,'validate_manifest',return_value=m),mock.patch.object(r,'validate_original'),mock.patch.dict('sys.modules',modules),mock.patch.object(r.runpy,'run_path',return_value=ev),mock.patch.object(r.readback,'check_camera',side_effect=cpu_check),*[mock.patch.object(r.faulthandler,k) for k in ('enable','register','unregister','disable')]]:st.enter_context(item)
            if failure=='npz':st.enter_context(mock.patch.object(r.frames.np,'savez',side_effect=OSError('disk write failure')))
            if failure:
                with self.assertRaises((ValueError,RuntimeError,OSError)):r.worker(None,None,output,arm)
            else:r.worker(None,None,output,arm)
        self.assertIs(RenderCamera.get_picture,orig_get);self.assertIs(Camera.capture,orig_capture)
        if failure not in ('constructor','unknown_camera'):self.assertTrue(counters['close'])
        if failure in ('initial','reset_missing','reset_raise','npz','constructor','unknown_camera'):self.assertEqual(counters['step'],0)
        if failure=='step_missing':self.assertEqual(counters['step'],10);self.assertFalse((output/'frames/010-record.json').exists())
        if failure!='close_raise' and failure:self.assertFalse((output/'result.json').exists())
        if not failure:
            self.assertEqual(counters['step'],59);self.assertEqual(counters['capture'],305)
            self.assertEqual(counters['read_state'],[0,0,10,20,30,40,50]);self.assertEqual(counters['encoded'],12)
            self.assertEqual(len(counters['read_images']),66)
        return m
    def test_real_worker_full_59_actions_60_frames_and_all_modalities(self):
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            out=Path(td)/'123'
            for arm in r.ARMS:m=self.run_worker(out/arm,arm)
            result=r.collect(out,{arm:0 for arm in r.ARMS},m)
            self.assertTrue(result['passed']);self.assertEqual(len(result['frame_comparisons']),60)
            for coverage in result['original_rgb_comparison'].values():
                self.assertEqual((coverage['known_requests'],coverage['unknown_requests']),(1,5));self.assertFalse(coverage['all_original_requests_verified'])
            target=out/r.ARMS[1]
            def reject_json(name,change):
                path=target/name;raw=path.read_text();value=json.loads(raw);change(value);path.write_text(json.dumps(value))
                try:
                    with self.assertRaises(ValueError):r.collect(out,{arm:0 for arm in r.ARMS},m)
                finally:path.write_text(raw)
            reject_json('gpu.json',lambda v:v.update(uuid='different'))
            reject_json('initial-gate.json',lambda v:v.update(state_sha256='0'*64))
            reject_json('result.json',lambda v:v['snapshots'][10].update(record_sha256='0'*64))
            reject_json('request-inputs.json',lambda v:v[0]['original_rgb_comparison'].update(status='unknown',per_image=None))
            progress=target/'progress.jsonl';original_progress=progress.read_text();lines=[json.loads(x) for x in original_progress.splitlines()]
            lines[0]['snapshot']=lines[1]['snapshot'];progress.write_text(''.join(json.dumps(x)+'\n' for x in lines))
            try:
                with self.assertRaises(ValueError):r.collect(out,{arm:0 for arm in r.ARMS},m)
            finally:progress.write_text(original_progress)
            payload=target/'frames/010-observations.npz';raw=payload.read_bytes();payload.write_bytes(raw+b'tampered')
            try:
                with self.assertRaises(ValueError):r.collect(out,{arm:0 for arm in r.ARMS},m)
            finally:payload.write_bytes(raw)

    def test_actual_worker_failure_paths_restore_overlay_and_never_manufacture_frames(self):
        for failure in ('constructor','unknown_camera','reset_raise','reset_missing','initial','step_raise','step_missing','npz','close_raise'):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory(dir=HERE) as td:self.run_worker(Path(td)/'123'/r.ARMS[1],r.ARMS[1],failure)

if __name__=='__main__':unittest.main()
