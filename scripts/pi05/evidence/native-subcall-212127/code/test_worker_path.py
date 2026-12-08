"""Actual worker loop with CPU simulator/dependency substitutes, real trace/PNGs.

No simulator imports, CUDA calls, ptrace policy changes or GPU allocation occur.
Does not test native rendering; it tests the production request/action/output path.
"""
import copy
import ctypes
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock
import numpy as np
import runner as r
from actions import physical_targets,controller_targets
from pairing import load_png

HERE=Path(__file__).parent


def plain(v):
    if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [plain(x) for x in v]
    if isinstance(v,np.ndarray):return v.tolist()
    return v


class Tests(unittest.TestCase):
    def run_worker(self,output,arm,bad_initial=False):
        reference=json.loads((HERE/'failure-211976_33/initial-states.jsonl').read_text())
        trace=[json.loads(x) for x in (HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()]
        prefix=r.reconstruct(trace);saved=reference['state']
        images={k:load_png(HERE/'failure-211976_33/initial-images'/f'30028-{k}.png',v) for k,v in saved['initial_images_sha256'].items()}
        if bad_initial:images['fixed_cam']=images['fixed_cam'].copy();images['fixed_cam'].flat[0]^=1
        task=types.SimpleNamespace(scene=types.SimpleNamespace(gpu_sim_enabled=False,parallel_in_single_scene=False),
            backend=types.SimpleNamespace(render_backend='sapien_cuda',render_device=types.SimpleNamespace(pci_string='cpu-test')),
            num_envs=1,control_freq=20,episode_prompts=[saved['prompt']],prompt=saved['prompt'],background=saved['background'],
            device='cpu',_velocity_belts=[types.SimpleNamespace(velocity=x) for x in saved['belt_velocity']],get_state_dict=lambda:copy.deepcopy(saved['physics']))
        class Env:
            def __init__(self):self.steps=0;self.closed=False;self.unwrapped=task
            def reset(self,seed,options):
                assert seed==30028 and options=={'reconfigure':True}
                return {'step':0},{}
            def step(self,action):
                np.testing.assert_array_equal(action,np.asarray(prefix[self.steps]['env_action'],dtype=np.float32))
                self.steps+=1
                return {'step':self.steps},np.array([0.]),np.array([False]),np.array([False]),{'success':np.array([False])}
            def close(self):self.closed=True
        env=Env();last_state=np.asarray(prefix[0]['absolute_target'],dtype=np.float32)
        image_steps=[];state_steps=[];encoded=[]
        def image_read(obs):image_steps.append(obs['step']);return images
        def state_read(obs):state_steps.append(obs['step']);return last_state.copy()
        ev=dict(torch=types.SimpleNamespace(set_num_threads=lambda n:None,cuda=types.SimpleNamespace(get_device_properties=lambda _:types.SimpleNamespace(uuid='GPU-CPU-test'))),
            np=np,verify_gpu=lambda:'cpu-test',resolve_background_pool=lambda _:tuple(range(185)),
            build_randomization_config=lambda *a:types.SimpleNamespace(),get_task=lambda _:types.SimpleNamespace(env_cls='test'),
            make_env=lambda *a,**kw:env,images_from_obs=image_read,state_from_obs=state_read,physical_targets=physical_targets,
            env_action=lambda value,device:controller_targets(value)[None],plain=plain,render_snapshot=lambda *a:copy.deepcopy(saved['render_identity']),
            episode_provenance=lambda *a,**kw:copy.deepcopy(saved['official_provenance']),dataclasses=types.SimpleNamespace(asdict=lambda x:x),
            png=lambda v:encoded.append(v.shape) or 'cpu-only-encoding-placeholder')
        camera=type('Camera',(),{'capture':lambda self:None})
        render=type('RenderCamera',(),{'get_picture':lambda self,names:None})
        modules={name:types.ModuleType(name) for name in ('mani_skill','mani_skill.render','mani_skill.utils','mani_skill.utils.structs','mani_skill.utils.structs.render_camera','mani_skill.sensors','mani_skill.sensors.camera')}
        modules['mani_skill.render'].SAPIEN_RENDER_SYSTEM='3.0'
        modules['mani_skill.utils.structs.render_camera'].RenderCamera=render
        modules['mani_skill.sensors.camera'].Camera=camera
        root=output.parent.parent;output.mkdir(parents=True)
        with mock.patch.dict(os.environ,{'SLURM_JOB_ID':'123'}),mock.patch.object(r,'OUTPUT_ROOT',root),mock.patch.object(r,'slurm_gate',return_value='123'),mock.patch.object(r,'validate_manifest',return_value={'prefix':prefix}),mock.patch.dict('sys.modules',modules),mock.patch.object(r.runpy,'run_path',return_value=ev),mock.patch.object(importlib.metadata,'version',side_effect=lambda n:'3.0.3' if n=='sapien' else '3.0.0b22'),mock.patch.object(r,'instrument_bound',side_effect=lambda f,*a:f),mock.patch.object(ctypes,'CDLL',return_value=types.SimpleNamespace(prctl=lambda *a:0)),mock.patch.object(r.faulthandler,'enable'),mock.patch.object(r.faulthandler,'register'),mock.patch.object(r.faulthandler,'unregister'),mock.patch.object(r.faulthandler,'disable'):
            if bad_initial:
                with self.assertRaises(ValueError):r.worker(HERE/'unused.json','cpu-only',output,arm)
            else:r.worker(HERE/'unused.json','cpu-only',output,arm)
        self.assertTrue(env.closed)
        if bad_initial:self.assertEqual(env.steps,0);return
        self.assertEqual(env.steps,59)
        self.assertEqual(state_steps,[0,0,10,20,30,40,50])
        self.assertEqual(len(encoded),12)
        self.assertEqual(len(image_steps),1+6+59)
        records=r.read(output/'request-inputs.json')
        self.assertEqual([x['step'] for x in records],[0,10,20,30,40,50])
        self.assertEqual([x['original_rgb_comparison']['status'] for x in records],['matched']+['unknown']*5)
        coverage=r.read(output/'result.json')['original_rgb_comparison']
        self.assertEqual((coverage['known_requests'],coverage['matched_requests'],coverage['unknown_requests']),(1,1,5))
        self.assertFalse(coverage['all_original_requests_verified'])
    def test_actual_worker_both_arms_full_59_steps_and_coverage_roundtrip(self):
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            output=Path(td)/'123'
            for arm in ('bare','marked'):self.run_worker(output/arm,arm)
            comparison=r.compare_arms(output,{'bare':0,'marked':0})
            self.assertTrue(comparison['ab_equivalent']);self.assertTrue(comparison['comparison_passed'])
            self.assertFalse(comparison['all_original_requests_verified'])
            self.assertEqual(comparison['interpretation'],'not_reproduced_fixed_actions_limited_original_coverage')
    def test_actual_worker_initial_rgb_failure_executes_zero_actions(self):
        with tempfile.TemporaryDirectory(dir=HERE) as td:self.run_worker(Path(td)/'123/marked','marked',bad_initial=True)

if __name__=='__main__':unittest.main()
