import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import formal_remote as f
import formal_follow as local


class FormalTests(unittest.TestCase):
    def test_resource_thresholds_require_all_conditions(self):
        limits={'gpu_peak_fraction':.8,'gpu_min_free_mib':4096,'rss_peak_bytes':1000}
        value={'samples':2,'sampled_gpu_peak_mib':10000,'gpu_total_mib':24000,'sampled_process_tree_rss_peak_bytes':500}
        f.resource_gate(value,limits)
        for change in ({'samples':1},{'sampled_gpu_peak_mib':20000},{'gpu_total_mib':14000},{'sampled_process_tree_rss_peak_bytes':1001}):
            with self.assertRaises(AssertionError):f.resource_gate({**value,**change},limits)
    def test_submit_one_then_remaining_and_no_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            c={'output':d}
            with patch.object(f.subprocess,'check_output',return_value='12345;cluster\n') as submit:
                self.assertEqual(f.submit_once(c,Path(d)/'contract.json','abc','first'),'12345')
                argv=submit.call_args.args[0];self.assertIn('--array=0',argv);self.assertIn('--gres=gpu:1',argv)
                self.assertEqual(f.submit_once(c,Path(d)/'contract.json','abc','first'),'12345');self.assertEqual(submit.call_count,1)
                f.submit_once(c,Path(d)/'contract.json','abc','remaining');self.assertIn('--array=1-233%4',submit.call_args.args[0])
    def test_lost_submission_receipt_stops_without_retry(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(f.subprocess,'check_output',side_effect=RuntimeError('lost stdout')) as submit:
                with self.assertRaises(RuntimeError):f.submit_once({'output':d},Path(d)/'c','a','first')
                with self.assertRaises(AssertionError):f.submit_once({'output':d},Path(d)/'c','a','first')
                self.assertEqual(submit.call_count,1)
    def test_accounting_lag_waits_and_failure_stops(self):
        responses=['42_0|RUNNING|0:0|\n','42_0|COMPLETED|0:0|\n']
        def query(args,**kw):return responses.pop(0) if args[0]=='sacct' else ''
        with patch.object(f.subprocess,'check_output',side_effect=query),patch.object(f.time,'sleep'):
            self.assertEqual(f.wait_job('42',[0],{'signal':None}),{'42_0':('COMPLETED','0:0')})
        with patch.object(f.subprocess,'check_output',return_value='42_0|FAILED|1:0|\n'):
            with self.assertRaises(RuntimeError):f.wait_job('42',[0],{'signal':None})
    def test_dispatch_gate_failure_never_submits_remaining(self):
        with tempfile.TemporaryDirectory() as d:
            c={'output':d,'checkpoint':d,'training':{'checkpoint_id':'cid'}}
            with patch.dict(os.environ,{'TMUX':'test'}),patch.object(f,'validate_contract',return_value=c),patch.object(f,'verify',return_value={'checkpoint_id':'cid'}),patch.object(f,'submit_once',return_value='55') as submit,patch.object(f,'wait_job',return_value={'55_0':('COMPLETED','0:0')}),patch.object(f,'first_gate',side_effect=AssertionError('resource or artifact gate')):
                with self.assertRaises(AssertionError):f.dispatch(Path(d)/'contract','digest')
            self.assertEqual(submit.call_count,1);self.assertEqual(submit.call_args.args[-1],'first')
            self.assertTrue((Path(d)/'failed-stopped.json').exists());self.assertFalse((Path(d)/'complete.json').exists())
    def test_training_requires_queue_normal_complete_before_export(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(f,'QUEUE',Path(d)):
                self.assertEqual(f.training(),{'ready':False})
                (Path(d)/'failed-stopped.json').write_text('{"error":"fail"}')
                with self.assertRaises(RuntimeError):f.training()
    def test_remote_dispatch_intent_stops_ambiguous_restart(self):
        with tempfile.TemporaryDirectory() as d:
            prepared={'output':'/output/token','path':'/output/token/contract.json','sha256':'digest'}
            with patch.object(local,'remote_python',side_effect=RuntimeError('ssh lost')) as launch:
                with self.assertRaises(RuntimeError):local.start_remote(prepared,Path(d))
                with self.assertRaises(AssertionError):local.start_remote(prepared,Path(d))
                self.assertEqual(launch.call_count,1)
    def test_cancel_at_popen_return_keeps_handle_and_reaps_child(self):
        import signal
        import sys
        original=subprocess.Popen;children=[]
        def popen(*args,**kwargs):
            proc=original(*args,**kwargs);children.append(proc);local.CANCEL['signal']=signal.SIGTERM;return proc
        try:
            with patch.object(local.subprocess,'Popen',side_effect=popen):
                with self.assertRaises(InterruptedError):local.execute([sys.executable,'-c','import time;time.sleep(60)'],grace=.1)
            self.assertEqual(len(children),1);self.assertIsNotNone(children[0].poll())
        finally:
            local.CANCEL['signal']=None
            for proc in children:
                if proc.poll() is None:proc.kill();proc.wait()
    def test_mutually_consistent_wrong_summary_identity_is_rejected(self):
        c={'training':{'checkpoint_id':'right'}}
        good={'checkpoint_id':'right','protocol_id':f.PROTOCOL,'paired_initial_states_verified':True,'cells':[{}]*234}
        f.validate_summary_identity(good,c)
        for change in ({'checkpoint_id':'wrong'},{'protocol_id':'wrong'},{'paired_initial_states_verified':False},{'cells':[{}]*233}):
            with self.assertRaises(AssertionError):f.validate_summary_identity({**good,**change},c)
    def test_selection_requires_all_validation_events_and_true_best(self):
        root=Path('/run')
        events=[{'step':step,'val_loss':1/step,'val_frames':1392,'checkpoint':str(root/str(step))}
                for step in [100,200,*range(1000,10001,1000)]]
        best={**events[-1],'checkpoint':'/run/best-step-10000'}
        f.validate_selection(events,best,root)
        badsets=[events[:-1],events+[events[-1]],events[:2]+events[3:]]
        for change in ({'val_frames':1391},{'val_loss':float('nan')},{'val_loss':float('inf')},{'checkpoint':'/another/10000'}):
            bad=copy.deepcopy(events);bad[-1].update(change);badsets.append(bad)
        for bad in badsets:
            with self.assertRaises(AssertionError):f.validate_selection(bad,best,root)
        stale={**events[1],'checkpoint':'/run/best-step-200'}
        with self.assertRaises(AssertionError):f.validate_selection(events,stale,root)
        tied=copy.deepcopy(events);tied[1]['val_loss']=events[-1]['val_loss']
        tied_best={**tied[1],'checkpoint':'/run/best-step-200'};f.validate_selection(tied,tied_best,root)
        with self.assertRaises(AssertionError):f.validate_selection(tied,best,root)
    def test_sync_trace_rejects_wrong_clock_and_target(self):
        import numpy as np
        from actions import controller_targets,physical_targets
        q=np.array([0,-.7,0,-2,0,1.5,0,.01,.01],np.float32)
        initial={'state':{'physics':{'articulations':{'panda_wristcam':[[0]*13+q.tolist()]}}}}
        hold=physical_targets(np.r_[q[:7],q[7]/.04]);raw=np.tile(hold,(10,1))
        request={'event':'request','request_id':0,'observation_step':0,'ready_step':2,'raw_action_chunk':raw.tolist()}
        rows=[request]+[{'event':'action','request_id':0,'step':i,'time_s':i/20,'source':'wait' if i<=2 else 'new',
                       'absolute_target':hold.tolist(),'env_action':controller_targets(hold)[None].tolist(),'success':i==3} for i in range(1,4)]
        ep={'length':3,'first_success_length':3,'success':True}
        self.assertEqual(f.verify_sync_trace(rows,ep,initial),1)
        bad=copy.deepcopy(rows);bad[1]['time_s']=.1
        with self.assertRaises(AssertionError):f.verify_sync_trace(bad,ep,initial)
        bad=copy.deepcopy(rows);bad[1]['absolute_target'][0]=.2
        with self.assertRaises(AssertionError):f.verify_sync_trace(bad,ep,initial)


if __name__=='__main__':unittest.main()
