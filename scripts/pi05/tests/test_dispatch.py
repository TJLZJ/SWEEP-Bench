import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dispatch_pilot import submit_once,parse_accounting,wait_accounting

class DispatchTests(unittest.TestCase):
    def test_acknowledged_submission_is_never_repeated(self):
        with tempfile.TemporaryDirectory() as d,patch('dispatch_pilot.subprocess.check_output',return_value='123;cluster\n') as submit:
            state=Path(d)
            self.assertEqual(submit_once(state,['sbatch','example']),'123')
            self.assertEqual(submit_once(state,['sbatch','example']),'123')
            self.assertEqual(submit.call_count,1)
    def test_ambiguous_submission_is_fail_closed(self):
        with tempfile.TemporaryDirectory() as d,patch('dispatch_pilot.subprocess.check_output',side_effect=RuntimeError('disconnect')) as submit:
            state=Path(d)
            with self.assertRaises(RuntimeError):submit_once(state,['sbatch','example'])
            with self.assertRaisesRegex(RuntimeError,'Unresolved submit intent'):submit_once(state,['sbatch','example'])
            self.assertEqual(submit.call_count,1)

    def test_array_accounting_expansion_exit_codes_and_missing_cells(self):
        complete='\n'.join(f'123_{i}|COMPLETED|0:0' for i in range(6))
        self.assertEqual(len(wait_accounting(lambda:complete,'123',attempts=1)),6)
        for bad in ('123_[0-5]|COMPLETED|0:0',complete.rsplit('\n',1)[0],complete.replace('COMPLETED|0:0','COMPLETED|1:0',1),complete.replace('COMPLETED','FAILED',1)):
            with self.assertRaises(RuntimeError):wait_accounting(lambda:bad,'123',attempts=1)
    def test_complete_running_rows_wait_for_accounting_transition(self):
        completed='\n'.join(f'123_{i}|COMPLETED|0:0' for i in range(6))
        replies=iter([completed.replace('COMPLETED','RUNNING'),completed])
        pauses=[]
        self.assertEqual(len(wait_accounting(lambda:next(replies),'123',attempts=2,pause=pauses.append)),6)
        self.assertEqual(pauses,[10])

if __name__=='__main__':unittest.main()
