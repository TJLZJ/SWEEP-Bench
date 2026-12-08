import json
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest import mock
import launch_once as l
import runner as r

class Tests(unittest.TestCase):
    def test_exact_24_and_three_prior_diagnostics_terminal_with_empty_queue(self):
        accounting=''.join(f'211976_{i}|COMPLETED|0:0|node5|\n' for i in sorted(l.INDICES))
        valid=['',accounting,'212084|FAILED|1:0|node5\n','212127|COMPLETED|0:0|node5\n','212155|COMPLETED|0:0|node5\n']
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
            root=Path(td);cap=root/'recovery-v1/capacity8';cap.mkdir(parents=True)
            r.write(cap/'state.json',{'status':'paused'})
            for job in ('194482','211976'):
                (cap/job).mkdir();r.write(cap/job/'intent.json',{'receipt_sha256':'x'});r.write(cap/job/'result.json',{'receipt_sha256':'x'})
            with mock.patch.object(l,'FORMAL_ROOT',root),mock.patch.object(l.getpass,'getuser',return_value='jianzhongchen'):
                with mock.patch.object(l,'query',side_effect=valid):self.assertEqual(len(l.live_gate()['cells']),24)
                badcases=[["active\n"],['',accounting.replace('211976_33|COMPLETED','211976_33|RUNNING')],['',accounting.splitlines()[0]+'\n'],['',accounting,'212084|RUNNING|0:0|node5\n'],valid[:3]+['212127|RUNNING|0:0|node5\n'],valid[:3]+[''],valid[:4]+['212155|RUNNING|0:0|node5\n'],valid[:4]+['']]
                for responses in badcases:
                    with mock.patch.object(l,'query',side_effect=responses),self.assertRaises(ValueError):l.live_gate()
                (cap/'state.json').write_text(json.dumps({'status':'following'}))
                with mock.patch.object(l,'query',side_effect=valid),self.assertRaisesRegex(ValueError,'paused'):l.live_gate()
                (cap/'state.json').write_text(json.dumps({'status':'paused'}));(cap/'211976/result.json').unlink()
                with mock.patch.object(l,'query',side_effect=valid),self.assertRaisesRegex(ValueError,'Unfinished'):l.live_gate()
    def exercise(self,cancel=None,response=None,held=False,query_fault=False):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
            root=Path(td);(root/'runner.py').write_text('prepared');(root/'proof').write_text('observer stopped')
            r.write(root/'gate.json',{'array_id':'211976','array_terminal':True,'owned_queue_empty':True,'observer_stopped':True,'observer_lock_available':True,'pending_mutation':False,'evidence_files':{str(root/'proof'):r.sha(root/'proof')}})
            r.write(root/'review.json',{'status':'passed','manifest_sha256':l.MANIFEST,'bundle_files_sha256':{'runner.py':r.sha(root/'runner.py')}})
            r.write(root/'launcher-review.json',{'status':'passed','manifest_sha256':l.MANIFEST,'launcher_sha256':r.sha(l.__file__),'runner_review_sha256':r.sha(root/'review.json')})
            launcher_review_sha=r.sha(root/'launcher-review.json')
            locks=tuple(root/f'scheduler{i}.lock' for i in range(3))
            for path in locks:path.touch()
            lock_path=locks[1];holder=lock_path.open('r')
            if held:fcntl.flock(holder,fcntl.LOCK_EX|fcntl.LOCK_NB)
            old={sig:signal.getsignal(sig) for sig in (signal.SIGTERM,signal.SIGINT)}
            try:
                realwrite=r.write
                def persist(path,obj):
                    realwrite(path,obj)
                    if Path(path).name in ('intent.json','receipt.json'):
                        for scheduler in locks:
                            with scheduler.open('r') as check:
                                with self.assertRaises(BlockingIOError):fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    if cancel=='intent' and Path(path).name=='intent.json':signal.raise_signal(signal.SIGTERM)
                def validate(*args):
                    if cancel=='validation':signal.raise_signal(signal.SIGTERM)
                with mock.patch.object(l,'SCHEDULER_LOCKS',locks),mock.patch.object(r,'HERE',root),mock.patch.object(r,'OUTPUT_ROOT',root/'outputs'),mock.patch.object(l,'REVIEW',r.sha(root/'review.json')),mock.patch.dict(os.environ,{'TMUX':'test'}),mock.patch.object(r,'validate_manifest',side_effect=validate),mock.patch.object(l,'live_gate',return_value={'exact24':True}),mock.patch.object(r,'write',side_effect=persist),mock.patch.object(l,'query',side_effect=([subprocess.CalledProcessError(1,'squeue')] if query_fault else [])+['','99|COMPLETED|0:0|node5|00:01\n']),mock.patch.object(l.time,'sleep'),mock.patch.object(subprocess,'run',side_effect=response if isinstance(response,BaseException) else None,return_value=response or subprocess.CompletedProcess([],0,'99\n','')) as submit:
                    if held or cancel or response:
                        expected=BlockingIOError if held else type(response) if isinstance(response,BaseException) else ValueError
                        with self.assertRaises(expected):l.main(root/'gate.json',r.sha(root/'gate.json'),launcher_review_sha)
                    else:l.main(root/'gate.json',r.sha(root/'gate.json'),launcher_review_sha)
                    count=submit.call_count
                    if cancel or held:self.assertEqual(count,0)
                    else:
                        self.assertEqual(count,1)
                        argv=submit.call_args.args[0]
                        for arg in ('--no-requeue','--gres=gpu:1','--nodelist=node5','--time=01:30:00'):self.assertIn(arg,argv)
                    intent=root/'outputs/launch-v1/intent.json'
                    if intent.exists():
                        with self.assertRaises(ValueError):l.main(root/'gate.json',r.sha(root/'gate.json'),launcher_review_sha)
                        self.assertEqual(submit.call_count,count)
                    if not cancel and not held and response is None:self.assertEqual(r.read(root/'outputs/launch-v1/receipt.json')['job_id'],'99')
                    if response is not None:self.assertFalse((root/'outputs/launch-v1/receipt.json').exists())
            finally:
                holder.close()
                for sig,handler in old.items():signal.signal(sig,handler)
    def test_held_scheduler_lock_blocks_submission(self):self.exercise(held=True)
    def test_submit_timeout_unknown_never_retried(self):self.exercise(response=subprocess.TimeoutExpired('sbatch',60))
    def test_terminal_accounting_is_exact(self):
        self.assertTrue(l.terminal_accounting('99|COMPLETED|0:0|node5|1:00\n','99'))
        for text in ('','99|RUNNING|0:0|node5','100|COMPLETED|0:0|node5','99|COMPLETED|0:0|node5\n99.batch|COMPLETED|0:0|node5'):
            self.assertFalse(l.terminal_accounting(text,'99'))
    def test_one_submit_receipt_and_repeat_closed(self):self.exercise()
    def test_cancel_after_validation_zero_submit(self):self.exercise(cancel='validation')
    def test_cancel_after_intent_zero_submit_and_repeat_closed(self):self.exercise(cancel='intent')
    def test_query_fault_waits_without_resubmission(self):self.exercise(query_fault=True)
    def test_socket_error_prefix_is_still_unknown_receipt(self):self.exercise(response=subprocess.CompletedProcess([],1,'','sbatch: error: Batch job submission failed: Socket timed out'))
    def test_unknown_response_never_retried(self):self.exercise(response=subprocess.CompletedProcess([],0,'ambiguous\n',''))

if __name__=='__main__':unittest.main()
