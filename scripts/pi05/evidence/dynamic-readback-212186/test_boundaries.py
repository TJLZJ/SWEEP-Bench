"""CPU fail-closed gates and real own-process cleanup, never GPU/native imports."""
import os,json,signal,sys,tempfile,subprocess,unittest,types
from pathlib import Path
from unittest import mock
import runner as r
HERE=Path(__file__).parent
class Tests(unittest.TestCase):
    def test_allocation_requires_single_slurm_and_fixed_hash(self):
        env={'SLURM_JOB_ID':'123','CUDA_VISIBLE_DEVICES':'0','PYTHONHASHSEED':'0'}
        with mock.patch.dict(os.environ,env,clear=True):self.assertEqual(r.allocation(),'123')
        for change in ({'SLURM_JOB_ID':'x'},{'CUDA_VISIBLE_DEVICES':''},{'SLURM_ARRAY_TASK_ID':'3'},{'PYTHONHASHSEED':'random'}):
            with self.subTest(change=change),mock.patch.dict(os.environ,{**env,**change},clear=True),self.assertRaises(ValueError):r.allocation()
    def test_wrong_scope_and_missing_review_cannot_import_or_create(self):
        with tempfile.TemporaryDirectory(dir=HERE) as td,mock.patch.object(r,'allocation',return_value='123'),mock.patch.object(r,'validate_manifest',return_value={}),mock.patch.object(r.runpy,'run_path') as importer,mock.patch.object(r,'HERE',Path(td)),mock.patch.object(r,'OUTPUT_ROOT',Path(td)/'outputs'):
            with self.assertRaises(ValueError):r.worker(None,None,Path(td)/'wrong','cuda_original')
            with self.assertRaises(FileNotFoundError):r.run(None,'digest','review')
            importer.assert_not_called();self.assertFalse((Path(td)/'outputs').exists())
    def test_nonzero_exit_never_accepts_a_completed_result(self):
        for codes in ({r.ARMS[0]:0,r.ARMS[1]:1},{r.ARMS[0]:75},{r.ARMS[0]:0,r.ARMS[1]:130}):
            result=r.collect(Path('/unused'),codes,{})
            self.assertFalse(result['passed']);self.assertEqual(result['interpretation'],'failed_or_incomplete')
    def test_overlay_live_branch_gate_rejects_unknown_before_any_native_call(self):
        import torch
        ns=types.SimpleNamespace
        render_device=ns(is_cuda=lambda:True,pci_string='PCI')
        backend=ns(sim_backend='physx_cpu',render_backend='sapien_cuda',render_device=render_device)
        scene=ns(gpu_sim_enabled=False,parallel_in_single_scene=False,backend=backend)
        calls=[]
        class Camera:
            def get_picture(self,names):calls.append(names);return ['baseline']
        class Sensor:
            def capture(self):calls.append('capture')
        camera=Camera();camera.name='head_camera';camera.scene=scene;camera._render_cameras=[object()]
        original=Camera.get_picture;capture=Sensor.capture
        m={'expected_textures':{'head_camera':['Color','Position']},'targets':{'get_picture':{},'capture':{}}}
        for changes in ({'version':'3.1'},{'uid':'unknown'},{'names':['Color']},{'gpu_sim':True},{'backend':'sapien_cpu'},{'pci':'other'}):
            with self.subTest(changes=changes),mock.patch.object(r,'validate_original'):
                camera.name=changes.get('uid','head_camera');scene.gpu_sim_enabled=changes.get('gpu_sim',False);backend.render_backend=changes.get('backend','sapien_cuda')
                with self.assertRaises(ValueError):
                    with r.transport_overlay(Camera,Sensor,'cuda_original',m,torch.device('cuda:0'),changes.get('pci','PCI'),changes.get('version','3.0'),mock.Mock()):camera.get_picture(changes.get('names',['Color','Position']))
                self.assertEqual(calls,[]);self.assertIs(Camera.get_picture,original);self.assertIs(Sensor.capture,capture)

    def test_real_timeout_cancel_and_registration_cleanup(self):
        sys.path.insert(0,str(r.REPO/'scripts/pi05'))
        for mode in ('stall','cancel','registration'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory(dir=HERE) as td:
                out=Path(td);flag={'signal':signal.SIGTERM if mode=='cancel' else None};spawn=subprocess.Popen
                def register(*args,**kw):
                    proc=spawn(*args,**kw)
                    if mode=='registration':flag['signal']=signal.SIGTERM
                    return proc
                with mock.patch.object(subprocess,'Popen',side_effect=register):
                    code=r.base.supervise([sys.executable,'-c','import time;time.sleep(60)'],out,flag,startup=.15,stall=.1,wall=.3,poll=.01,allow_native=False)
                self.assertEqual(code,75 if mode=='stall' else 130)
                identity=r.read(out/'child.json');live=r.base.process_identity(identity['pid'])
                self.assertFalse(live and live['start']==identity['start'] and live['state']!='Z')
                self.assertFalse((out/'native-stack-status.json').exists())
    def test_successful_child_exit_is_reaped(self):
        sys.path.insert(0,str(r.REPO/'scripts/pi05'))
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            out=Path(td)
            self.assertEqual(r.base.supervise([sys.executable,'-c','raise SystemExit(0)'],out,{'signal':None},poll=.01,allow_native=False),0)
            identity=r.read(out/'child.json');self.assertIsNone(r.base.process_identity(identity['pid']))
if __name__=='__main__':unittest.main()
