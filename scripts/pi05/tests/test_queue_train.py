import copy
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import queue_train as q


def pilot():
    conditions=[(m,e) for m in ('sync','async','rtc') for e in (3,10)]
    return {'stage':'pilot','protocol_id':q.PROTOCOL,'checkpoint_id':q.CID,'paired_initial_states_verified':True,
        'pairing_rule':{'schema':'strict_scene_bounded_rgb_v2','shape':[224,224,3],'max_abs':4,'mean_abs':.001,'changed_pixel_fraction':.001},
        'artifact_checks':[str(i) for i in range(6)],
        'combined_seed_batches':[{'task':q.EXPECTED['task'],'mode':m,'execute':e,'n':20,'speed':.25,'background_scope':'official_table_subset'} for m,e in conditions],
        'initial_image_comparisons':[{'task':q.EXPECTED['task'],'seed':seed,'speed':.25,'background_scope':'official_table_subset',
            'comparisons':[{'left':f'{a[0]}-e{a[1]}','right':f'{b[0]}-e{b[1]}',
                'views':{v:{'max_abs':0,'mean_abs':0,'changed_pixel_fraction':0} for v in ('fixed_cam','wrist_cam')}}
                for a,b in itertools.combinations(conditions,2)]} for seed in range(10000,10020)]}


class QueueTests(unittest.TestCase):
    def test_pilot_requires_complete_matrix_and_frozen_bounds(self):
        value=pilot();q.validate_pilot(value)
        mutations=[lambda x:x.update(protocol_id='old'),lambda x:x.update(paired_initial_states_verified=False),
            lambda x:x['combined_seed_batches'].pop(),lambda x:x['initial_image_comparisons'].pop(),
            lambda x:x['initial_image_comparisons'][0]['comparisons'].pop(),
            lambda x:x['initial_image_comparisons'][0]['comparisons'][0]['views']['fixed_cam'].update(max_abs=5)]
        for mutate in mutations:
            bad=copy.deepcopy(value);mutate(bad)
            with self.assertRaises(AssertionError):q.validate_pilot(bad)
    def test_predecessor_old_marker_missing_exit_and_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);log=root/'train.log'
            (root/'run.json').write_text(json.dumps({'task':'libero_spatial_task00','horizon':10,'requested_steps':10000,
                'batch_size':32,'fsdp_devices':1,'openpi_commit':q.OPENPI}))
            self.assertFalse(q.predecessor_ready(root,log))
            (root/'completed.json').write_text('{"steps":200}');log.write_text('TRAINING_COMPLETE x\nLIBERO_TRAIN_EXIT=0\n')
            self.assertFalse(q.predecessor_ready(root,log))
            (root/'completed.json').write_text('{"steps":10000}');log.write_text('TRAINING_COMPLETE x\n')
            self.assertFalse(q.predecessor_ready(root,log))
            log.write_text('TRAINING_COMPLETE x\nLIBERO_TRAIN_EXIT=0\n');self.assertTrue(q.predecessor_ready(root,log))
            (root/'completed.json').unlink();log.write_text('LIBERO_TRAIN_EXIT=1\n')
            with self.assertRaises(RuntimeError):q.predecessor_ready(root,log)
    def test_resource_readiness_does_not_lock_gpu(self):
        from types import SimpleNamespace
        with (patch.object(q,'predecessor_ready',return_value=False),patch.object(q,'try_lock',side_effect=AssertionError('must not lock')),
             patch.object(q.subprocess,'check_output',side_effect=AssertionError('not needed'))):
            self.assertFalse(q.readiness()[0])
        with (patch.object(q,'predecessor_ready',return_value=True),patch.object(q,'try_lock',side_effect=AssertionError('must not lock')),
             patch.object(q.subprocess,'check_output',return_value=q.GPU_UUID+', 512'),patch.object(q.os,'statvfs') as stat):
            self.assertFalse(q.readiness()[0]);stat.assert_not_called()
        with (patch.object(q,'predecessor_ready',return_value=True),patch.object(q.subprocess,'check_output',return_value=q.GPU_UUID+', 1'),
             patch.object(q.os,'statvfs',return_value=SimpleNamespace(f_bavail=q.MIN_FREE-1,f_frsize=1))):
            self.assertFalse(q.readiness()[0])
        with (patch.object(q,'predecessor_ready',return_value=True),patch.object(q.subprocess,'check_output',return_value=q.GPU_UUID+', 1'),
             patch.object(q.os,'statvfs',return_value=SimpleNamespace(f_bavail=q.MIN_FREE,f_frsize=1))):
            self.assertTrue(q.readiness()[0])
    def test_exclusive_locks_and_inherited_trainer_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);lock=root/'gpu.lock'
            with q.try_lock(lock) as fd:
                self.assertIsNotNone(fd)
                with q.try_lock(lock) as second:self.assertIsNone(second)
                code="import fcntl,os,sys;f=open(sys.argv[1],'a');\ntry:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);sys.exit(5)\nexcept BlockingIOError:pass\nos.fstat(int(sys.argv[2]))"
                q.launch_once(root,{},[fd],{'signal':None},argv=[sys.executable,'-c',code,str(lock),str(fd)],cwd=root)
            with q.try_lock(lock) as fd:self.assertIsNotNone(fd)
            with patch.object(q.subprocess,'Popen',side_effect=AssertionError('must not spawn twice')):
                with self.assertRaises(FileExistsError):q.launch_once(root,{},[],{'signal':None},argv=['false'],cwd=root)
    def test_failed_launch_retains_intent(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaises(FileNotFoundError):q.launch_once(root,{},[],{'signal':None},argv=['/missing/executable'],cwd=root)
            self.assertTrue((root/'start-intent.json').exists());self.assertFalse((root/'complete.json').exists())
    def test_cancel_stops_process_group_without_complete(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);marker=root/'pids.json';ready=root/'ready';cancel={'signal':None}
            grandchild="import signal,time,sys;from pathlib import Path;signal.signal(signal.SIGTERM,signal.SIG_IGN);Path(sys.argv[1]).write_text('ok');time.sleep(60)"
            code="import subprocess,signal,sys,os,json,time;from pathlib import Path;signal.signal(signal.SIGTERM,signal.SIG_IGN);p=subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[3]]);Path(sys.argv[2]).write_text(json.dumps([os.getpid(),p.pid]));time.sleep(60)"
            def cancel_when_ready():
                deadline=time.monotonic()+10
                while not ready.exists() and time.monotonic()<deadline:time.sleep(.05)
                cancel['signal']=signal.SIGTERM
            thread=threading.Thread(target=cancel_when_ready);thread.start()
            with self.assertRaises(InterruptedError):q.launch_once(root,{},[],cancel,argv=[sys.executable,'-c',code,grandchild,str(marker),str(ready)],cwd=root)
            thread.join();self.assertTrue(ready.exists());self.assertFalse((root/'complete.json').exists())
            for pid in json.loads(marker.read_text()):
                status=subprocess.run(['ps','-o','stat=','-p',str(pid)],capture_output=True,text=True).stdout.strip()
                self.assertTrue(not status or status.startswith('Z'),status)
    def test_command_is_same_run_full_batch32_resume(self):
        args=q.command();self.assertIn('--resume',args)
        for key,value in {'--steps':'10000','--batch-size':'32','--fsdp-devices':'1','--horizon':'10','--validate-every':'1000','--output':str(q.RUN_ROOT)}.items():
            self.assertEqual(args[args.index(key)+1],value)


if __name__=='__main__':unittest.main()
