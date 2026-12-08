import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np
import torch
import readback as r

REPO=Path('/shared/home/jianzhongchen/Projects/SWEEP-Bench')

def actual_camera_get_obs():
    tree=ast.parse((REPO/'.venv/lib/python3.12/site-packages/mani_skill/sensors/camera.py').read_text())
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='Camera')
    fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='get_obs')
    ns={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual Camera.get_obs>','exec'),ns)
    return ns['get_obs']

class Native:
    def __init__(self,images):self.images=images;self.last=None;self.calls=[]
    def get_picture(self,name):
        if self.last is not None:self.last.fill(99)
        self.last=self.images[name].copy();self.calls.append(name);return self.last

class Camera:
    def __init__(self,images):
        self._render_cameras=[Native(images)]
        device=NS(is_cuda=lambda:True,pci_string='0000:01:00.0')
        self.scene=NS(gpu_sim_enabled=False,parallel_in_single_scene=False,
            backend=NS(sim_backend='physx_cpu',render_backend='sapien_cuda',render_device=device))
    def get_picture(self,names):
        return [torch.from_numpy(self._render_cameras[0].images[n].copy())[None] for n in names]

class Sensor:
    get_obs=actual_camera_get_obs()
    def __init__(self):
        images={'Color':np.arange(24,dtype=np.uint8).reshape(2,3,4),
                'PositionSegmentation':np.arange(-12,12,dtype=np.int16).reshape(2,3,4)}
        self.camera=Camera(images)
        self.config=NS(shader_config=NS(texture_names={'Color':['rgb'],'PositionSegmentation':['position','depth','segmentation']},
            texture_transforms={'Color':lambda x:{'rgb':x[...,:3]},'PositionSegmentation':lambda x:{'position':x[...,:3],'depth':-x[...,[2]],'segmentation':x[...,[3]]}}))

FLAGS=dict(rgb=True,depth=True,position=False,segmentation=False,normal=False,albedo=False)
class ReadbackTests(unittest.TestCase):
    def test_owned_copy_before_next_native_buffer_reuse(self):
        native=Native({'A':np.array([1,2],dtype=np.int16),'B':np.array([3,4],dtype=np.int16)})
        raw=native.get_picture('A');naive=torch.from_numpy(raw)
        copied=r.owned_tensor(raw,'cpu');native.get_picture('B')
        self.assertEqual(naive.tolist(),[99,99]) # real red-capable zero-copy alias
        self.assertEqual(copied.tolist(),[1,2])
    def test_dtype_preservation_or_explicit_unsupported(self):
        for dtype in [np.bool_,np.uint8,np.uint16,np.uint32,np.int16,np.int32,np.float16,np.float32,np.float64]:
            with self.subTest(dtype=dtype):
                a=np.asarray([0,1],dtype=dtype)
                try:expected=torch.from_numpy(a)
                except TypeError:
                    with self.assertRaises(TypeError):r.owned_tensor(a,'cpu')
                else:
                    out=r.owned_tensor(a,'cpu');self.assertEqual(out.dtype,expected.dtype);self.assertEqual(out.numpy().dtype,a.dtype)
    def test_strided_input_becomes_owned_without_value_or_dtype_change(self):
        raw=np.arange(24,dtype=np.float64).reshape(4,6)[:,::2]
        a=r.owning_array(raw);self.assertTrue(a.flags.owndata and a.flags.c_contiguous);np.testing.assert_array_equal(a,raw)
        raw.fill(99);self.assertFalse(np.all(a==99))
    def test_unsupported_complex_and_non_native_endian_refused(self):
        for a in [np.array([1+2j]),np.array([1],dtype='>i4')]:
            with self.assertRaises(ValueError):r.owning_array(a)
    def test_non_owning_tensor_input_refused(self):
        with self.assertRaises(ValueError):r.owned_to_tensor(np.arange(4)[1:],'cpu')
    def test_production_camera_gate_rejects_branches_order_device(self):
        camera=Camera({})
        good=dict(device='cuda:0',pci='0000:01:00.0',renderer_version='3.0',names=['Color'],expected_names=['Color'])
        self.assertEqual(r.check_camera(camera,**good),['Color'])
        for override in [{'device':'cpu'},{'device':'cuda:1'},{'pci':'0000:02:00.0'},{'renderer_version':'3.1'},{'names':['Position']},{'names':['Color','Color']}]:
            with self.subTest(override=override),self.assertRaises(ValueError):r.check_camera(camera,**{**good,**override})
        for field in ['gpu_sim_enabled','parallel_in_single_scene']:
            setattr(camera.scene,field,True)
            with self.assertRaises(ValueError):r.check_camera(camera,**good)
            setattr(camera.scene,field,False)
        camera.scene.backend.sim_backend='physx_cuda'
        with self.assertRaises(ValueError):r.check_camera(camera,**good)
    def test_same_frame_real_get_obs_full_raw_and_transform_coverage(self):
        sensor=Sensor();original=Camera.get_picture
        with patch.object(r,'check_camera',side_effect=lambda c,d,p,v,n,e:list(n)):
            result=r.compare_camera(sensor,Camera,original,FLAGS,'cpu','unused','3.0',['Color','PositionSegmentation'],lambda *x:None)
        self.assertTrue(result['passed']);self.assertEqual(set(result['raw']),{'Color','PositionSegmentation'})
        self.assertEqual(set(result['transformed']['PositionSegmentation']),{'position','depth','segmentation'})
        self.assertIs(Camera.get_picture,original)
    def test_next_native_read_cannot_overwrite_candidate_previous_texture(self):
        camera=Camera({'Color':np.array([1],dtype=np.int16),'Position':np.array([2],dtype=np.int16)})
        with patch.object(r,'check_camera',return_value=['Color','Position']):
            values=r.cpu_readback(camera,['Color','Position'],device='cpu',pci='x',renderer_version='3.0',expected_names=['Color','Position'])
        self.assertEqual([v.item() for v in values],[1,2])
    def test_native_exception_restores_method_and_propagates(self):
        sensor=Sensor();original=Camera.get_picture
        with patch.object(r,'check_camera',side_effect=lambda c,d,p,v,n,e:list(n)),patch.object(sensor.camera._render_cameras[0],'get_picture',side_effect=RuntimeError('native')):
            with self.assertRaisesRegex(RuntimeError,'native'):r.compare_camera(sensor,Camera,original,FLAGS,'cpu','x','3.0',['Color','PositionSegmentation'],lambda *x:None)
        self.assertIs(Camera.get_picture,original)
    def test_logger_failure_restores_binding(self):
        sensor=Sensor();original=Camera.get_picture
        with self.assertRaisesRegex(OSError,'log'):
            r.compare_camera(sensor,Camera,original,FLAGS,'cuda:0','0000:01:00.0','3.0',['Color','PositionSegmentation'],lambda *x:(_ for _ in ()).throw(OSError('log')))
        self.assertIs(Camera.get_picture,original)
    def test_coverage_drift_before_native_read(self):
        sensor=Sensor();original=Camera.get_picture
        with self.assertRaisesRegex(ValueError,'coverage'):
            r.compare_camera(sensor,Camera,original,FLAGS,'cuda:0','0000:01:00.0','3.0',['Color'],lambda *x:None)
        self.assertIs(Camera.get_picture,original);self.assertEqual(sensor.camera._render_cameras[0].calls,[])
    def test_exact_nan_inf_signed_zero_and_stride(self):
        a=torch.from_numpy(np.array([0.,np.nan,np.inf,-np.inf],dtype=np.float32))
        self.assertTrue(r.compare_tensors(a,a.clone())['passed'])
        b=a.clone();b[0]=-0.;self.assertFalse(r.compare_tensors(a,b)['passed'])
        b=a.clone();b[1]=1.;self.assertFalse(r.compare_tensors(a,b)['nonfinite_equal'])
        a=torch.ones(2,3);b=torch.ones(3,2).T
        self.assertFalse(r.compare_tensors(a,b)['metadata_equal'])
    def test_data_difference_is_failure_without_tolerance(self):
        a=torch.ones(2);b=a.clone();b[0]=torch.nextafter(b[0],torch.tensor(2.))
        self.assertFalse(r.compare_tensors(a,b)['passed'])
    def test_shader_output_mismatch_does_not_pass_raw_equal(self):
        sensor=Sensor();calls=[]
        def transform(x):calls.append(1);return {'rgb':x[...,:3]+(len(calls)%2)}
        sensor.config.shader_config.texture_transforms['Color']=transform
        with patch.object(r,'check_camera',side_effect=lambda c,d,p,v,n,e:list(n)):
            v=r.compare_camera(sensor,Camera,Camera.get_picture,FLAGS,'cpu','x','3.0',['Color','PositionSegmentation'],lambda *x:None)
        self.assertTrue(all(x['passed'] for x in v['raw'].values()));self.assertFalse(v['passed'])

    def test_real_five_camera_shader_transforms_all_ten_textures(self):
        from dataclasses import dataclass, field
        from typing import Any, Callable
        tree=ast.parse((REPO/'.venv/lib/python3.12/site-packages/mani_skill/render/shaders.py').read_text())
        selected=[]
        for node in tree.body:
            if isinstance(node,ast.ClassDef) and node.name=='ShaderConfig':selected.append(node)
            elif isinstance(node,ast.FunctionDef) and node.name=='default_position_texture_transform':selected.append(node)
            elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('rt_texture_transforms','rt_texture_names','PREBUILT_SHADER_CONFIGS') for t in node.targets):selected.append(node)
        ns=dict(dataclass=dataclass,field=field,Any=Any,Callable=Callable,torch=torch)
        exec(compile(ast.Module(body=selected,type_ignores=[]),'<actual shader configs>','exec'),ns)
        fixture=json.loads((Path(__file__).parent/'fixture/initial-states.jsonl').read_text())['state']['render_identity']['cameras']
        total=0;modalities=set()
        for uid,config in fixture.items():
            shader=ns['PREBUILT_SHADER_CONFIGS'][config['shader_pack']];h,w=config['height'],config['width']
            if uid=='hand_camera':
                textures={'Color':np.arange(h*w*4,dtype=np.uint8).reshape(h,w,4),'PositionSegmentation':np.arange(h*w*4,dtype=np.int16).reshape(h,w,4)}
            else:
                textures={'Color':np.linspace(0,1,h*w*4,dtype=np.float32).reshape(h,w,4),'Position':np.linspace(-2,2,h*w*4,dtype=np.float32).reshape(h,w,4)}
            sensor=Sensor();sensor.camera=Camera(textures);sensor.config=NS(shader_config=shader)
            with patch.object(r,'check_camera',side_effect=lambda c,d,p,v,n,e:list(n)):
                result=r.compare_camera(sensor,Camera,Camera.get_picture,FLAGS,'cpu','x','3.0',list(textures),lambda *x:None)
            self.assertTrue(result['passed'],uid);total+=len(result['raw'])
            for value in result['transformed'].values():modalities.update(value)
        self.assertEqual(len(fixture),5);self.assertEqual(total,10)
        self.assertEqual(modalities,{'rgb','position','depth','segmentation'})

if __name__=='__main__':unittest.main()
