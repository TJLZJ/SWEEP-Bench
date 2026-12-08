"""CPU-only isolation, unchanged control loop and owned-copy integration seams."""
import ast,copy,hashlib,json,os,subprocess,sys,tempfile,types,unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock
import numpy as np
import torch
import source_guard as guard
import transport_v2 as t
import cpu_readback
import evaluate_isolated as isolated

ROOT=guard.ROOT
class Tests(unittest.TestCase):
 def test_actual_worker_child_interpreter_has_no_hashseed_and_new_imports(self):
  with tempfile.TemporaryDirectory(dir=ROOT/'.tmp') as td,mock.patch.dict(os.environ,{'PYTHONHASHSEED':'0','PYTHONPATH':'/wrong/old'}):
   p=Path(td)/'report.json'
   code='import os,json,pathlib,importlib.util;import protocol;pathlib.Path('+repr(str(p))+').write_text(json.dumps({"hashseed":os.environ.get("PYTHONHASHSEED"),"protocol":protocol.__file__,"task":importlib.util.find_spec("sweep_bench").origin}))'
   with (Path(td)/'log').open('w') as log:pid,status=isolated.run_worker([sys.executable,'-c',code],log,{'signal':None})
   self.assertEqual(status,0);v=json.loads(p.read_text());self.assertIsNone(v['hashseed'])
   self.assertEqual(Path(v['protocol']).resolve(),ROOT/'scripts/pi05/protocol.py');self.assertEqual(Path(v['task']).resolve(),ROOT/'sweep_bench/__init__.py')
 def test_actual_policy_python_shell_clears_hash_before_interpreter(self):
  env={**os.environ,'PYTHONHASHSEED':'0','PI05_PYTHON':sys.executable,'PYTHONPATH':'/wrong/old'}
  code='import os,json,importlib.util;import protocol;print(json.dumps({"hashseed":os.getenv("PYTHONHASHSEED"),"protocol":protocol.__file__,"task":importlib.util.find_spec("sweep_bench").origin}))'
  v=json.loads(subprocess.check_output(['bash',str(ROOT/'scripts/pi05/run_python.sh'),'-c',code],env=env,text=True))
  self.assertIsNone(v['hashseed']);self.assertEqual(Path(v['protocol']).resolve(),ROOT/'scripts/pi05/protocol.py');self.assertEqual(Path(v['task']).resolve(),ROOT/'sweep_bench/__init__.py')
 def test_original_action_loop_and_runtime_prediction_asts_unchanged(self):
  old=Path(guard.read_lock()['original_root'])/'scripts/pi05'
  def first_for(path):
   main=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
   return next(n for n in ast.walk(main) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='ep')
  self.assertEqual(ast.dump(first_for(old/'evaluate.py')),ast.dump(first_for(ROOT/'scripts/pi05/evaluate.py')))
  def runtime(path):return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='Runtime')
  self.assertEqual(ast.dump(runtime(old/'policy_server.py')),ast.dump(runtime(ROOT/'scripts/pi05/policy_server.py')))
 def test_source_guard_rejects_mixed_import_hashseed_and_wrong_runtime(self):
  with mock.patch.dict(os.environ,{'PYTHONHASHSEED':'0'}),self.assertRaisesRegex(ValueError,'Hash seed'):guard.check('evaluate.py')
  module=types.SimpleNamespace(__file__='/wrong/old/protocol.py')
  with mock.patch.dict(sys.modules,{'protocol':module}),mock.patch.object(sys.modules['__main__'],'__file__',str(ROOT/'scripts/pi05/evaluate.py')),self.assertRaisesRegex(ValueError,'Mixed checkout'):guard.check('evaluate.py')
  with mock.patch.object(sys,'prefix','/wrong/runtime'),mock.patch.object(sys.modules['__main__'],'__file__',str(ROOT/'scripts/pi05/evaluate.py')),self.assertRaisesRegex(ValueError,'runtime'):guard.check('evaluate.py')
 def test_sdk_and_candidate_hashes_are_live(self):
  self.assertEqual(len(guard.verify_sdk()),9)
  wrong=guard.read_lock();wrong['sdk_files']={str(ROOT/'scripts/pi05/cpu_readback.py'):'0'*64}
  with mock.patch.object(guard,'read_lock',return_value=wrong),self.assertRaisesRegex(ValueError,'drift'):guard.verify_sdk()
 def exercise_transport(self,fault=None):
  lock=guard.read_lock();uid='hand_camera';width=height=128
  class Native:
   def __init__(self):self.color=np.arange(width*height*4,dtype=np.uint8).reshape(height,width,4);self.pos=np.ones((height,width,4),dtype=np.int16)
   def get_picture(self,name):return self.color if name=='Color' else self.pos
  native=Native();native.width=width;native.height=height
  class Camera:
   def get_picture(self,names):raise AssertionError('Native CUDA path must never be called')
  original=Camera.get_picture;camera=Camera();camera.name=uid;camera._render_cameras=[native]
  modules={k:types.ModuleType(k) for k in ('mani_skill','mani_skill.utils','mani_skill.utils.structs','mani_skill.utils.structs.render_camera','mani_skill.render')}
  modules['mani_skill.utils.structs.render_camera'].RenderCamera=Camera;modules['mani_skill.render'].SAPIEN_RENDER_SYSTEM='3.0'
  device=torch.device
  with tempfile.TemporaryDirectory(dir=ROOT/'.tmp') as td,ExitStack() as stack:
   for patch in (mock.patch.dict(sys.modules,modules),mock.patch.object(t.inspect,'getsourcefile',return_value=lock['get_picture']['file']),mock.patch.object(t.inspect,'getsource',return_value='stub'),mock.patch.object(t,'read_lock',return_value={**lock,'get_picture':{**lock['get_picture'],'function_source_sha256':hashlib.sha256(b'stub').hexdigest()}}),mock.patch.object(torch,'device',side_effect=lambda x:device('cpu') if str(x)=='cuda:0' else device(x)),mock.patch.object(cpu_readback,'check_camera',side_effect=lambda camera,device,pci,version,names,expected:list(names))):stack.enter_context(patch)
   def invoke():
    with t.installed('cpu-test',Path(td)):
     if fault=='constructor':raise RuntimeError('constructor failed')
     if fault=='uid':camera.name='unknown'
     if fault=='dimensions':native.width=1
     if fault=='texture':return camera.get_picture(['Color'])
     values=camera.get_picture(['PositionSegmentation','Color']);before=values[1].clone();native.color.fill(0)
     self.assertTrue(torch.equal(values[1],before));self.assertEqual(values[0].dtype,torch.int16);self.assertEqual(values[1].dtype,torch.uint8)
   if fault:
    with self.assertRaises((RuntimeError,ValueError)):invoke()
   else:invoke()
   self.assertIs(Camera.get_picture,original);finish=json.loads((Path(td)/'transport-finish.json').read_text());self.assertTrue(finish['restored'])
   if fault:self.assertIsNotNone(finish['error_type'])
   else:self.assertEqual(finish['texture_order'][uid],['PositionSegmentation','Color']);self.assertEqual(finish['calls'][uid],1)
 def test_real_owned_copy_preserves_dtype_order_lifetime(self):self.exercise_transport()
 def test_overlay_constructor_and_unknown_paths_restore(self):
  for fault in ('constructor','uid','dimensions','texture'):
   with self.subTest(fault=fault):self.exercise_transport(fault)

if __name__=='__main__':unittest.main()
