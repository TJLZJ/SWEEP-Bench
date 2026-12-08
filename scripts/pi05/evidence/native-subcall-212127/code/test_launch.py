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
    def test_exact_24_terminal_required_and_owned_queue_empty(self):
        accounting=''.join(f'211976_{i}|COMPLETED|0:0|node5|\n' for i in sorted(l.INDICES))
        with mock.patch.object(l.getpass,'getuser',return_value='jianzhongchen'):
            with mock.patch.object(l,'query',side_effect=['',accounting,'212084|FAILED|1:0|node5\n']):self.assertEqual(len(l.live_gate()['cells']),24)
            for responses in (["active\n"],['',accounting.replace('211976_33|COMPLETED','211976_33|RUNNING')],['',accounting.splitlines()[0]+'\n'],['',accounting,'212084|RUNNING|0:0|node5\n'],['',accounting,'']):
                with mock.patch.object(l,'query',side_effect=responses):
                    with self.assertRaises(ValueError):l.live_gate()
    def exercise(self,cancel=None,response=None,held=False):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
            root=Path(td);(root/'runner.py').write_text('prepared');(root/'proof').write_text('observer stopped')
            r.write(root/'gate.json',{'array_id':'211976','array_terminal':True,'owned_queue_empty':True,'observer_stopped':True,'observer_lock_available':True,'pending_mutation':False,'evidence_files':{str(root/'proof'):r.sha(root/'proof')}})
            r.write(root/'runner-review.json',{'status':'passed','manifest_sha256':l.MANIFEST,'runner_sha256':r.sha(root/'runner.py')})
            lock_path=root/'scheduler.lock';lock_path.touch();holder=lock_path.open('r')
            if held:fcntl.flock(holder,fcntl.LOCK_EX|fcntl.LOCK_NB)
            old={sig:signal.getsignal(sig) for sig in (signal.SIGTERM,signal.SIGINT)}
            try:
                realwrite=r.write
                def persist(path,obj):
                    realwrite(path,obj)
                    if cancel=='intent' and Path(path).name=='intent.json':signal.raise_signal(signal.SIGTERM)
                def validate(*args):
                    if cancel=='validation':signal.raise_signal(signal.SIGTERM)
                with mock.patch.object(l,'SCHEDULER_LOCKS',(lock_path,)),mock.patch.object(r,'HERE',root),mock.patch.object(r,'OUTPUT_ROOT',root/'outputs'),mock.patch.object(l,'REVIEW',r.sha(root/'runner-review.json')),mock.patch.dict(os.environ,{'TMUX':'test'}),mock.patch.object(r,'validate_manifest',side_effect=validate),mock.patch.object(l,'live_gate',return_value={'exact24':True}),mock.patch.object(r,'write',side_effect=persist),mock.patch.object(l,'query',side_effect=['','99|COMPLETED|0:0|node5|00:01\n']),mock.patch.object(subprocess,'run',side_effect=response if isinstance(response,BaseException) else None,return_value=response or subprocess.CompletedProcess([],0,'99\n','')) as submit:
                    if held or cancel or response:
                        expected=BlockingIOError if held else type(response) if isinstance(response,BaseException) else ValueError
                        with self.assertRaises(expected):l.main(root/'gate.json',r.sha(root/'gate.json'))
                    else:l.main(root/'gate.json',r.sha(root/'gate.json'))
                    count=submit.call_count
                    if cancel or held:self.assertEqual(count,0)
                    else:
                        self.assertEqual(count,1)
                        argv=submit.call_args.args[0]
                        for arg in ('--no-requeue','--gres=gpu:1','--nodelist=node5','--time=01:30:00'):self.assertIn(arg,argv)
                    intent=root/'outputs/launch-v2/intent.json'
                    if intent.exists():
                        with self.assertRaises(ValueError):l.main(root/'gate.json',r.sha(root/'gate.json'))
                        self.assertEqual(submit.call_count,count)
                    if not cancel and not held and response is None:self.assertEqual(r.read(root/'outputs/launch-v2/receipt.json')['job_id'],'99')
                    if response is not None:self.assertFalse((root/'outputs/launch-v2/receipt.json').exists())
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
    def test_unknown_response_never_retried(self):self.exercise(response=subprocess.CompletedProcess([],0,'ambiguous\n',''))

if __name__=='__main__':unittest.main()
