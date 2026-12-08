import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
import runner as r

HERE=Path(__file__).parent

class RunnerTests(unittest.TestCase):
    def test_real_prefix_exact_58_and_one_unreturned(self):
        trace=[json.loads(x) for x in (HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()]
        rows=r.reconstruct(trace)
        self.assertEqual(len(rows),59)
        self.assertEqual(rows[-1]['request_id'],5)
        self.assertEqual(rows[-1]['step'],59)
        self.assertEqual(rows[-1]['source'],'new')
        self.assertEqual([x['step'] for x in rows],list(range(1,60)))
        for old in (x for x in trace if x['event']=='action'):
            self.assertEqual(rows[old['step']-1]['env_action'],old['env_action'])
    def test_wrong_seed_truncated_trace_and_action_rejected(self):
        trace=[json.loads(x) for x in (HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()]
        for mutate in (lambda t:t[0].update(episode_seed=30022),lambda t:t.pop(),
                       lambda t:t[-1]['env_action'][0].__setitem__(0,100)):
            bad=copy.deepcopy(trace);mutate(bad)
            with self.assertRaises((ValueError,AssertionError)):r.reconstruct(bad)
    def test_request_order_and_observation_boundary_rejected(self):
        trace=[json.loads(x) for x in (HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()]
        next(x for x in trace if x['event']=='request' and x['request_id']==3)['observation_step']=29
        with self.assertRaises(ValueError):r.reconstruct(trace)
    def test_all_clones_validate_before_assignment_and_restore(self):
        a=type('A',(),{'f':lambda self:1});b=type('B',(),{'f':lambda self:2})
        af,bf=a.f,b.f
        def compile_fail(f,*args):
            if f is bf:raise ValueError('drift')
            return lambda self:3
        with mock.patch.object(r,'instrument_bound',compile_fail):
            with self.assertRaises(ValueError):
                with r.installed([(a,'f',{}),(b,'f',{})],None):pass
        self.assertIs(a.f,af);self.assertIs(b.f,bf)
        with mock.patch.object(r,'instrument_bound',lambda *a:lambda self:3):
            with self.assertRaises(KeyboardInterrupt):
                with r.installed([(a,'f',{}),(b,'f',{})],None):
                    self.assertEqual(a().f(),3);raise KeyboardInterrupt
        self.assertIs(a.f,af);self.assertIs(b.f,bf)
    def test_initial_hash_and_pixel_gate_before_actions(self):
        import numpy as np
        current={'initial_images_sha256':{'x':hashlib.sha256(b'\x00').hexdigest()}}
        ref={'episode_seed':30028,'state':current,'initial_state_sha256':r.state_sha(current)}
        r.initial_gate(current,ref,{'x':np.zeros(1,dtype=np.uint8)}, {'x':np.zeros(1,dtype=np.uint8)})
        with self.assertRaises(ValueError):r.initial_gate(current,ref,{'x':np.ones(1,dtype=np.uint8)}, {'x':np.zeros(1,dtype=np.uint8)})
        with self.assertRaises(ValueError):r.initial_gate({'other':1},ref,{}, {})
    def test_paths_and_launch_fail_closed(self):
        with mock.patch.dict(os.environ,{},clear=True):
            with self.assertRaises(ValueError):r.slurm_gate()
        with mock.patch.dict(os.environ,{'SLURM_JOB_ID':'123','SLURM_ARRAY_TASK_ID':'1'},clear=True):
            with self.assertRaises(ValueError):r.slurm_gate()
        with self.assertRaises(ValueError):r.output_path(Path('/shared/public/other/formal'), '123')
        with self.assertRaises(ValueError):r.output_path(r.OUTPUT_ROOT, '../formal')
    def test_native_identity_rejects_foreign_reused_and_dead(self):
        good={'pid':3,'start':10,'uid':7,'ppid':2,'state':'S'}
        self.assertTrue(r.owned_identity(good,good,2,7))
        for field,value in [('start',11),('uid',8),('ppid',4),('state','Z')]:
            bad={**good,field:value};self.assertFalse(r.owned_identity(good,bad,2,7))
    def test_native_unsupported_never_spawns_gdb(self):
        with tempfile.TemporaryDirectory(dir=HERE) as td, mock.patch.object(r,'process_identity',return_value=None),mock.patch.object(subprocess,'Popen') as pop:
            result=r.native_stack(123,{'pid':123},Path(td),lambda:False)
            self.assertEqual(result['status'],'identity_unavailable');pop.assert_not_called()
    def test_native_stopped_child_cancel_resumes_and_closes(self):
        identity={'pid':123,'start':10,'uid':os.getuid(),'ppid':os.getpid(),'state':'S'}
        signals=[];cancel={'value':False}
        def send(fd,sig):
            signals.append((fd,sig))
            if sig==signal.SIGSTOP:cancel['value']=True
        with tempfile.TemporaryDirectory(dir=HERE) as td, \
             mock.patch.object(r,'process_identity',return_value={**identity,'state':'T'}), \
             mock.patch.object(os,'pidfd_open',return_value=91,create=True), \
             mock.patch.object(signal,'pidfd_send_signal',side_effect=send,create=True), \
             mock.patch.object(os,'close') as close,mock.patch.object(subprocess,'Popen') as pop:
            result=r.native_stack(123,identity,Path(td),lambda:cancel['value'])
            self.assertEqual(result['status'],'cancelled_before_attach');pop.assert_not_called()
            self.assertEqual(signals,[(91,signal.SIGSTOP),(91,signal.SIGCONT)]);close.assert_called_once_with(91)
    def test_native_attach_timeout_reaps_gdb_resumes_child(self):
        identity={'pid':123,'start':10,'uid':os.getuid(),'ppid':os.getpid(),'state':'T'}
        debugger=mock.Mock(pid=999);debugger.poll.return_value=None
        with tempfile.TemporaryDirectory(dir=HERE) as td, \
             mock.patch.object(r,'process_identity',return_value=identity), \
             mock.patch.object(os,'pidfd_open',return_value=91,create=True), \
             mock.patch.object(signal,'pidfd_send_signal',create=True) as send, \
             mock.patch.object(os,'close') as close,mock.patch.object(os,'killpg') as kill, \
             mock.patch.object(subprocess,'Popen',return_value=debugger), \
             mock.patch.object(time,'monotonic',side_effect=[0,0,0,21]), \
             mock.patch.object(time,'sleep'):
            result=r.native_stack(123,identity,Path(td),lambda:False)
            self.assertEqual(result['status'],'capture_timeout');kill.assert_called_once_with(999,signal.SIGKILL)
            debugger.wait.assert_called_once_with(timeout=5)
            self.assertEqual(send.call_args_list,[mock.call(91,signal.SIGSTOP),mock.call(91,signal.SIGCONT)])
            close.assert_called_once_with(91)
    def test_comparison_separates_ab_equality_unknown_original_and_intervention(self):
        trace=[json.loads(x) for x in (HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()]
        requests=[x for x in trace if x['event']=='request'];commands=r.reconstruct(trace)
        inputs=[{'request_id':q['request_id'],'step':q['observation_step'],
                 'original_rgb_comparison':r.compare_request_rgb(q,requests[0]['input_image_sha256'])} for q in requests]
        coverage=r.request_coverage([x['original_rgb_comparison'] for x in inputs])
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            d=Path(td)
            for arm in ('bare','marked'):
                (d/arm).mkdir()
                for name,value in [('initial-gate.json',{'passed':True,'rgb_exact':True}),('request-inputs.json',inputs),('result.json',{'steps':59,'original_rgb_comparison':coverage})]:
                    (d/arm/name).write_text(json.dumps(value))
                (d/arm/'progress.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in commands))
            codes={'bare':0,'marked':0};result=r.compare_arms(d,codes)
            self.assertTrue(result['comparison_passed']);self.assertTrue(result['ab_equivalent'])
            self.assertFalse(result['all_original_requests_verified']);self.assertFalse(result['full_original_trajectory_equivalence_verified'])
            self.assertEqual(result['interpretation'],'not_reproduced_fixed_actions_limited_original_coverage')
            self.assertEqual(result['original_rgb_comparison']['bare']['unknown_requests'],5)
            (d/'marked/native-stack-status.json').write_text('{}')
            result=r.compare_arms(d,codes)
            self.assertTrue(result['diagnostic_intervention']);self.assertFalse(result['comparison_passed'])
            self.assertEqual(result['interpretation'],'intervention_inconclusive')
            (d/'marked/native-stack-status.json').unlink()
            for arm in ('bare','marked'):
                changed=copy.deepcopy(inputs);changed[0]['original_rgb_comparison']['status']='mismatch'
                changed[0]['original_rgb_comparison']['per_image']['fixed_cam']=False
                (d/arm/'request-inputs.json').write_text(json.dumps(changed))
                (d/arm/'result.json').write_text(json.dumps({'steps':59,'original_rgb_comparison':r.request_coverage([x['original_rgb_comparison'] for x in changed])}))
            result=r.compare_arms(d,codes)
            self.assertTrue(result['ab_equivalent']);self.assertFalse(result['comparison_passed'])
            self.assertEqual(result['interpretation'],'replay_diverged_inconclusive')
            (d/'marked/progress.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in commands[:-1]))
            with self.assertRaises(ValueError):r.compare_arms(d,codes)

    def test_progress_ignores_markers(self):
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            d=Path(td);first=r.progress(d)
            (d/'markers.jsonl').write_text('log spam')
            self.assertEqual(first,r.progress(d))
            (d/'progress.jsonl').write_text('{"step":1}\n')
            self.assertNotEqual(first,r.progress(d))
    @unittest.skipUnless(sys.platform=='linux','Linux process identity test')
    def test_real_cancel_and_stall_cleanup(self):
        for cancel in (True,False):
            with tempfile.TemporaryDirectory(dir=HERE) as td:
                d=Path(td);flag={'signal':signal.SIGTERM if cancel else None}
                code=r.supervise([sys.executable,'-c','import time;time.sleep(60)'],d,flag,
                    startup=.12,stall=.1,wall=.3,poll=.01,stack_after=.05,allow_native=False)
                self.assertEqual(code,130 if cancel else 75)
                ident=json.loads((d/'child.json').read_text())
                current=r.process_identity(ident['pid'])
                self.assertFalse(current and current['start']==ident['start'] and current['state']!='Z')
    @unittest.skipUnless(sys.platform=='linux','Linux real Popen registration race')
    def test_cancel_during_popen_registration(self):
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            flag={'signal':None};original=subprocess.Popen
            def spawn(*args,**kwargs):
                p=original(*args,**kwargs);flag['signal']=signal.SIGTERM;return p
            with mock.patch.object(subprocess,'Popen',side_effect=spawn):
                self.assertEqual(r.supervise([sys.executable,'-c','import time;time.sleep(60)'],Path(td),flag,
                    startup=10,stall=10,wall=10,poll=.01,allow_native=False),130)

if __name__=='__main__':unittest.main()
