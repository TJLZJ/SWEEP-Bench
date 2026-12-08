import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from evaluate_isolated import CellWriter,main,run_worker
from pairing import PAIRING_RULE,load_cell
from test_pairing import fixture


def child(root,index,previous=None,pid=None,change=None):
    root.mkdir(parents=True);(root/'videos').mkdir();(root/'videos/episode_0000.mp4').write_bytes(b'video')
    seed=10000+index;pid=100+index if pid is None else pid
    eps=[{'episode':0,'episode_seed':seed,'length':1,'success':False,'first_success_length':None,
          'physical_duration_s':.05,'end_reason':'failure'}]
    request=fixture(root,eps)[0]
    cfg={'worker_process_schema':'single_episode_v1','worker_pid':pid,'seed':seed,'requested_episodes':1,
         'task':'ConveyorAxleSeat-v0','inference_mode':'sync','replan_steps':3,'speed':.25,
         'background_scope':'official_table_subset','control_frequency':20,'delay_steps':2,'action_horizon':10,
         'timing_protocol':'controlled_steps_v1','platform_style':'box','pairing_rule':PAIRING_RULE,
         'protocol':{'protocol_id':'p'},'policy_identity':{'pid':999,'checkpoint':'/checkpoint','checkpoint_id':'c','protocol_id':'p'}}
    if change:cfg.update(change)
    stats={'errors':0,'resets':index+1,'checkpoint':'/checkpoint','predictions':index+1,
           'initial_inputs':([] if previous is None else previous['initial_inputs'])+[request],
           'latencies_s':[.1]*(index+1)}
    from transport_v2 import SCHEMA
    from source_guard import read_lock
    names=read_lock()['expected_textures']
    (root/'transport-start.json').write_text(json.dumps({'schema':SCHEMA,'device':'cuda:0'}))
    (root/'transport-finish.json').write_text(json.dumps({'schema':SCHEMA,'restored':True,'error_type':None,'calls':{k:3 for k in names},'textures':{k:{n:3 for n in v} for k,v in names.items()},'texture_order':names}))
    (root/'results.json').write_text(json.dumps({'config':cfg,'episodes':eps}))
    (root/'policy-stats.json').write_text(json.dumps(stats))
    trace=[{'event':'request','episode_seed':seed,'request_id':0,'observation_step':0,'ready_step':2,'input_image_sha256':request['image_sha256']},
           {'event':'action','episode_seed':seed,'request_id':0,'step':1,'time_s':.05}]
    (root/'trace.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in trace))
    return stats


class IsolatedTests(unittest.TestCase):
    def test_merge_uses_final_counters_and_episode_scoped_ids(self):
        with tempfile.TemporaryDirectory() as d:
            writer=CellWriter(Path(d)/'cell',10000,2);stats=None
            for index in range(2):
                root=writer.output/'workers'/str(index);stats=child(root,index,stats);writer.add(root,100+index)
            result=writer.finish()
            self.assertEqual(result['config']['worker_pids'],[100,101])
            self.assertEqual([x['episode'] for x in result['episodes']],[0,1])
            self.assertEqual(sorted(p.name for p in (writer.output/'videos').iterdir()),['episode_0000.mp4','episode_0001.mp4'])
            self.assertEqual(json.loads((writer.output/'policy-stats.json').read_text())['resets'],2)
            rows=[json.loads(x) for x in (writer.output/'trace.jsonl').read_text().splitlines()]
            self.assertEqual([(x['episode'],x['request_id']) for x in rows if x['event']=='request'],[(0,0),(1,0)])
            self.assertEqual(len(load_cell(writer.output/'results.json',result,stats)),2)
    def test_changed_worker_identity_or_pid_does_not_publish(self):
        changes=[{'task':'wrong'},{'inference_mode':'rtc'},{'replan_steps':10},{'speed':.4},
                 {'background_scope':'wrong'},{'protocol':{'protocol_id':'wrong'}},
                 {'policy_identity':{'pid':999,'checkpoint':'/checkpoint','checkpoint_id':'other','protocol_id':'p'}}]
        for change in changes:
            with self.subTest(change=change),tempfile.TemporaryDirectory() as d:
                w=CellWriter(Path(d)/'cell',10000,2);r=w.output/'workers'/'0';s=child(r,0);w.add(r,100)
                r=w.output/'workers'/'1';child(r,1,s,change=change)
                with self.assertRaises(AssertionError):w.add(r,101)
                self.assertFalse((w.output/'results.json').exists());self.assertEqual(len(w.rows),1)
    def test_requested_identity_and_incomplete_cell_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            w=CellWriter(Path(d)/'cell',10000,2,{'inference_mode':'rtc'});r=w.output/'workers'/'0';child(r,0)
            with self.assertRaises(AssertionError):w.add(r,100)
            with self.assertRaises(AssertionError):w.finish()
            self.assertFalse((w.output/'results.json').exists())
    def test_bad_cumulative_stats_and_duplicate_pid_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            w=CellWriter(Path(d)/'cell',10000,2);r=w.output/'workers'/'0';s=child(r,0);w.add(r,100)
            r=w.output/'workers'/'1';s=child(r,1,s)
            with self.assertRaises(AssertionError):w.add(r,100)
            s['resets']=3;(r/'policy-stats.json').write_text(json.dumps(s))
            with self.assertRaises(AssertionError):w.add(r,101)
            self.assertFalse((w.output/'results.json').exists())
    def test_child_nonzero_publishes_failure_only(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/'cell';argv=['evaluate_isolated.py','--server-url','http://localhost:1','--output',str(output),'--mode','sync','--execute','3','--episodes','2']
            with patch('evaluate_isolated.check_sources',return_value={}),patch('sys.argv',argv),patch('evaluate_isolated.cancellation_flag',return_value={'signal':None}),patch('evaluate_isolated.run_worker',return_value=(123,7)):
                with self.assertRaises(RuntimeError):main()
            self.assertFalse((output/'results.json').exists())
            self.assertFalse(json.loads((output/'failure.json').read_text())['complete'])
    def test_missing_worker_output_is_not_complete(self):
        with tempfile.TemporaryDirectory() as d:
            w=CellWriter(Path(d)/'cell',10000,1);r=w.output/'workers'/'0';child(r,0);(r/'initial-images/10000-wrist_cam.png').unlink()
            with self.assertRaises(AssertionError):w.add(r,100)
            self.assertFalse((w.output/'results.json').exists())
    def test_sigterm_reaps_worker_and_term_ignoring_grandchild(self):
        with tempfile.TemporaryDirectory() as d:
            marker=Path(d)/'pids.json';worker=Path(d)/'worker.py';driver=Path(d)/'driver.py'
            worker.write_text("import os,signal,subprocess,sys,time,json\nfrom pathlib import Path\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\np=subprocess.Popen([sys.executable,'-c','import signal,time,sys;from pathlib import Path;signal.signal(signal.SIGTERM,signal.SIG_IGN);Path(sys.argv[1]).write_text(\"ready\");time.sleep(60)',sys.argv[1]+'.ready'])\nPath(sys.argv[1]).write_text(json.dumps([os.getpid(),p.pid]))\ntime.sleep(60)\n")
            driver.write_text("import sys\nfrom evaluate_isolated import cancellation_flag,run_worker\ntry:run_worker(sys.argv[1:],sys.stdout,cancellation_flag(),grace=.2)\nexcept InterruptedError:sys.exit(9)\n")
            proc=subprocess.Popen([sys.executable,str(driver),sys.executable,str(worker),str(marker)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            pids=[]
            try:
                deadline=time.monotonic()+10
                while not (marker.exists() and Path(str(marker)+'.ready').exists()) and time.monotonic()<deadline:time.sleep(.05)
                self.assertTrue(Path(str(marker)+'.ready').exists(),'Grandchild must confirm SIGTERM ignore before cancellation')
                pids=json.loads(marker.read_text());proc.send_signal(signal.SIGTERM)
                self.assertEqual(proc.wait(timeout=10),9)
                def running(pid):
                    result=subprocess.run(['ps','-o','stat=','-p',str(pid)],capture_output=True,text=True)
                    state=result.stdout.strip();return bool(state) and not state.startswith('Z')
                deadline=time.monotonic()+3
                while any(running(pid) for pid in pids) and time.monotonic()<deadline:time.sleep(.05)
                self.assertFalse(any(running(pid) for pid in pids))
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
                if pids:
                    try:os.killpg(pids[0],signal.SIGKILL)
                    except ProcessLookupError:pass

if __name__=='__main__':unittest.main()
