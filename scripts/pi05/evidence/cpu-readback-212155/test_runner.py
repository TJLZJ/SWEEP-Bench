import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
import runner as r

class RunnerTests(unittest.TestCase):
    def test_allocation_rejects_unallocated_array_and_hash_order(self):
        valid={'SLURM_JOB_ID':'123','CUDA_VISIBLE_DEVICES':'0','PYTHONHASHSEED':'0'}
        with patch.dict(os.environ,valid,clear=True):self.assertEqual(r.allocation(),'123')
        for change in [{'SLURM_JOB_ID':'bad'},{'CUDA_VISIBLE_DEVICES':''},{'SLURM_ARRAY_TASK_ID':'0'},{'PYTHONHASHSEED':'1'}]:
            with patch.dict(os.environ,{**valid,**change},clear=True),self.assertRaises(ValueError):r.allocation()
    def test_worker_output_guard_precedes_simulator_import(self):
        with patch.object(r,'allocation',return_value='123'),patch.object(r,'validate_manifest',return_value={}),patch.object(r.runpy,'run_path') as importer:
            with self.assertRaisesRegex(ValueError,'Output'):r.worker(None,None,Path('/forbidden'))
            importer.assert_not_called()
    def test_initial_gate_exact_state_and_rgb(self):
        image=np.array([[[1,2,3]]],dtype=np.uint8);hashes={'fixed_cam':r.hashlib.sha256(image.tobytes()).hexdigest()}
        state={'initial_images_sha256':hashes,'physics':{'q':[1.]}}
        ref={'episode_seed':30028,'state':state,'initial_state_sha256':r.state_sha(state)}
        r.initial_gate(state,ref,{'fixed_cam':image},{'fixed_cam':image.copy()})
        bad=copy.deepcopy(state);bad['physics']['q']=[2.]
        with self.assertRaises(ValueError):r.initial_gate(bad,ref,{'fixed_cam':image},{'fixed_cam':image})
        wrong=image.copy();wrong[0,0,0]=0
        with self.assertRaises(ValueError):r.initial_gate(state,ref,{'fixed_cam':image},{'fixed_cam':wrong})
    def test_manifest_byte_drift_rejected(self):
        with tempfile.TemporaryDirectory(dir=r.HERE) as d:
            p=Path(d)/'manifest.json';p.write_text('{}')
            with patch.object(r,'HERE',Path(d)),self.assertRaisesRegex(ValueError,'identity'):r.validate_manifest(p,'0'*64)
    def test_missing_manifest_review_blocks_run_before_output(self):
        with tempfile.TemporaryDirectory(dir=r.HERE) as d:
            with patch.object(r,'HERE',Path(d)),patch.object(r,'OUTPUT_ROOT',Path(d)/'outputs'),patch.object(r,'allocation',return_value='123'),patch.object(r,'validate_manifest',return_value={}):
                with self.assertRaises(FileNotFoundError):r.run(None,'digest','review')
                self.assertFalse((Path(d)/'outputs').exists())
    def test_supervisor_fast_exit_cleanup(self):
        sys.path.insert(0,str(r.REPO/'scripts/pi05'))
        with tempfile.TemporaryDirectory(dir=r.HERE) as d:
            code=r.supervise([sys.executable,'-c','raise SystemExit(7)'],Path(d),lambda:False,poll=.01)
            self.assertEqual(code,7)
    def test_supervisor_cancel_cleans_nested_setsid_term_ignoring_child(self):
        sys.path.insert(0,str(r.REPO/'scripts/pi05'))
        from recovery_monitor import proc_table
        with tempfile.TemporaryDirectory(dir=r.HERE) as d:
            out=Path(d);pidfile=out/'pid'
            child="import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(120)"
            code="import subprocess,sys,signal,time,pathlib;signal.signal(signal.SIGTERM,signal.SIG_IGN);p=subprocess.Popen([sys.executable,'-c',"+repr(child)+"],start_new_session=True);pathlib.Path("+repr(str(pidfile))+").write_text(str(p.pid));time.sleep(120)"
            start=time.monotonic()
            status=r.supervise([sys.executable,'-c',code],out,lambda:time.monotonic()-start>1,poll=.02)
            self.assertEqual(status,130);pid=int(pidfile.read_text());row=proc_table().get(pid)
            self.assertTrue(row is None or row.get('state')=='Z')

    def test_timeout_real_faulthandler_dump_is_nonempty_before_cleanup(self):
        sys.path.insert(0,str(r.REPO/'scripts/pi05'))
        with tempfile.TemporaryDirectory(dir=r.HERE) as d:
            out=Path(d)
            code="import os,pathlib,signal,faulthandler,time,json;p=pathlib.Path("+repr(str(out))+ ");pid=os.getpid();f=(p/(str(pid)+'.stack.log')).open('w');faulthandler.enable(f);faulthandler.register(signal.SIGUSR1,file=f,all_threads=True);(p/(str(pid)+'.ready.json')).write_text(json.dumps({'pid':pid}));(p/'initial-gate.json').write_text('{}');time.sleep(120)"
            status=r.supervise([sys.executable,'-c',code],out,lambda:False,startup=2,stall=.2,poll=.01,dump_wait=.2)
            self.assertEqual(status,75)
            stacks=list(out.glob('*.stack.log'));self.assertEqual(len(stacks),1)
            self.assertIn('File',stacks[0].read_text());pid=int(stacks[0].name.split('.')[0])
            self.assertFalse((Path('/proc')/str(pid)).exists())

    def test_supervisor_passes_explicit_asset_and_temp_environment(self):
        sys.path.insert(0,str(r.REPO/'scripts/pi05'))
        with tempfile.TemporaryDirectory(dir=r.HERE) as d:
            out=Path(d);env=r.worker_environment()
            code="import os,json,pathlib;pathlib.Path("+repr(str(out/'child-env.json'))+").write_text(json.dumps({k:os.environ[k] for k in "+repr(list(r.WORKER_ENV))+"}))"
            self.assertEqual(r.supervise([sys.executable,'-c',code],out,lambda:False,poll=.01,env=env),0)
            self.assertEqual(json.loads((out/'child-env.json').read_text()),r.WORKER_ENV)
            self.assertEqual(env.get('CUDA_VISIBLE_DEVICES'),os.environ.get('CUDA_VISIBLE_DEVICES'))
            self.assertEqual(env['TMPDIR'],str(r.REPO/'.tmp'))

if __name__=='__main__':unittest.main()
