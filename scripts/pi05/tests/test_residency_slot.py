from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import residency_slot as d


class SlotTests(unittest.TestCase):
    def setUp(self):
        parent=Path('.tmp/slot-tests');parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.plan=self.root/'plan.json';self.plan.write_text('{}')
        (self.root/'batch-1').mkdir();(self.root/'batch-1/receipt.json').write_text('{"job_id":"194482"}')
        self.patches=[mock.patch.dict(os.environ,{'TMUX':'fake'}),mock.patch.object(d.frozen,'validate_plan'),
                      mock.patch.object(d,'partition_snapshot',return_value='node2 node3 node4 node5'),
                      mock.patch.object(d,'throttle',return_value='verified'),mock.patch.object(d.time,'sleep')]
        for patch in self.patches:patch.start();self.addCleanup(patch.stop)

    def allocations(self,n):return [[f'194482_{i}','RUNNING','node3'] for i in range(n)]

    def invoke(self,queue_errors=False):
        queries=[];seen=[]
        def output(command,**kwargs):
            queries.append(command)
            if command[0]=='sbatch':return '999999\n'
            if command[0]=='squeue':
                if queue_errors and not seen:
                    seen.append(1);raise subprocess.TimeoutExpired(command,30)
                return ''
            if command[0]=='sacct':return '999999|COMPLETED|0:0\n'
            self.fail(command)
        with mock.patch.object(d,'allocation_rows',side_effect=[self.allocations(4),self.allocations(3)]), \
             mock.patch.object(d.subprocess,'check_output',side_effect=output), \
             mock.patch.object(d.subprocess,'run') as mutate:
            d.run(self.plan)
        return queries,mutate.call_args_list

    def test_waits_for_three_before_single_job_and_restores_only_after_terminal(self):
        queries,mutations=self.invoke()
        commands=[x for x in queries if x[0]=='sbatch'];self.assertEqual(len(commands),1)
        self.assertIn('--gres=gpu:1',commands[0]);self.assertIn('--exclude=node2,node3,node4',commands[0])
        self.assertIn('--partition=gpu',commands[0])
        self.assertIn('--no-requeue',commands[0]);self.assertFalse(any(x.startswith('--array') for x in commands[0]))
        self.assertEqual([x.args[0][-1] for x in mutations],['ArrayTaskThrottle=3','ArrayTaskThrottle=4'])
        intent=json.loads((self.root/'diagnostic-residency-ab/submission-intent.json').read_text())
        self.assertEqual(d.active_count(intent['allocation_rows']),3)
        receipt=json.loads((self.root/'diagnostic-residency-ab/submission-receipt.json').read_text())
        self.assertEqual(intent['placement'], d.PLACEMENT);self.assertEqual(receipt['placement'], d.PLACEMENT)
        self.assertEqual(receipt['command'], commands[0])
        self.assertEqual(json.loads((self.root/'diagnostic-residency-ab/capacity.json').read_text())['status'],'restored')
        with mock.patch.object(d.subprocess,'run') as again:d.run(self.plan)
        again.assert_not_called()

    def test_accounting_fault_does_not_duplicate_submission_or_restore_early(self):
        queries,mutations=self.invoke(True)
        self.assertEqual(sum(x[0]=='sbatch' for x in queries),1)
        self.assertEqual(len(mutations),2)

    def test_ambiguous_submission_is_retained_without_retry_or_early_restore(self):
        def output(command,**kwargs):raise subprocess.TimeoutExpired(command,120)
        with mock.patch.object(d,'allocation_rows',return_value=self.allocations(3)), \
             mock.patch.object(d.subprocess,'check_output',side_effect=output),mock.patch.object(d.subprocess,'run'):
            with self.assertRaises(subprocess.TimeoutExpired):d.run(self.plan)
        with mock.patch.object(d.subprocess,'check_output') as again:
            with self.assertRaisesRegex(AssertionError,'never submit twice'):d.run(self.plan)
        again.assert_not_called()
        self.assertTrue((self.root/'diagnostic-residency-ab/submission-intent.json').exists())

    def test_completing_or_suspended_allocations_are_counted(self):
        rows=[['a','PENDING',''],['b','RUNNING','node2'],['c','COMPLETING','node3'],
              ['d','SUSPENDED','node4'],['e','CONFIGURING','node5']]
        self.assertEqual(d.active_count(rows),4)

    def test_uncertain_throttle_stops_and_does_not_submit_on_restart(self):
        with mock.patch.object(d.subprocess,'run',side_effect=subprocess.TimeoutExpired('scontrol',30)), \
             mock.patch.object(d,'throttle',side_effect=['verified',AssertionError('unverified')]):
            with self.assertRaisesRegex(AssertionError,'unverified'):d.run(self.plan)
        with mock.patch.object(d.subprocess,'check_output') as query:
            with self.assertRaisesRegex(AssertionError,'uncertain throttle'):d.run(self.plan)
        query.assert_not_called()

    def test_restore_crash_resumes_existing_terminal_job_without_submission(self):
        calls=[]
        def query(cmd,**kwargs):
            calls.append(cmd)
            if cmd[0]=='sbatch':return '999999\n'
            if cmd[0]=='squeue':return ''
            return '999999|COMPLETED|0:0\n'
        def mutate(cmd,**kwargs):
            if cmd[-1]=='ArrayTaskThrottle=4':raise subprocess.TimeoutExpired(cmd,30)
        def verify(job,target):
            if target==4 and calls:raise AssertionError('restore unverified')
            return 'verified'
        with mock.patch.object(d,'allocation_rows',return_value=self.allocations(3)), \
             mock.patch.object(d.subprocess,'check_output',side_effect=query), \
             mock.patch.object(d.subprocess,'run',side_effect=mutate),mock.patch.object(d,'throttle',side_effect=verify):
            with self.assertRaisesRegex(AssertionError,'restore unverified'):d.run(self.plan)
        with mock.patch.object(d.subprocess,'check_output',side_effect=query),mock.patch.object(d.subprocess,'run') as resume:
            d.run(self.plan)
        self.assertEqual(sum(x[0]=='sbatch' for x in calls),1)
        self.assertEqual(resume.call_args.args[0][-1],'ArrayTaskThrottle=4')

    def test_visible_diagnostic_keeps_reserved_slot_even_if_accounting_says_terminal(self):
        queries=iter(['999999|COMPLETING|node3\n',''])
        seen=[]
        def query(cmd,**kwargs):
            if cmd[0]=='sbatch':return '999999\n'
            if cmd[0]=='squeue':
                value=next(queries);seen.append(value);return value
            return '999999|COMPLETED|0:0\n'
        def mutate(cmd,**kwargs):
            if cmd[-1]=='ArrayTaskThrottle=4':self.assertEqual(seen,['999999|COMPLETING|node3\n',''])
        with mock.patch.object(d,'allocation_rows',return_value=self.allocations(3)), \
             mock.patch.object(d.subprocess,'check_output',side_effect=query),mock.patch.object(d.subprocess,'run',side_effect=mutate):
            d.run(self.plan)

    def test_slot_wait_is_bounded_and_restores_without_submission(self):
        with mock.patch.object(d,'SLOT_WAIT_SECONDS',-1),mock.patch.object(d.subprocess,'run') as change, \
             mock.patch.object(d.subprocess,'check_output') as query:
            d.run(self.plan)
        query.assert_not_called()
        self.assertEqual(change.call_args.args[0][-1],'ArrayTaskThrottle=4')

    def test_definitive_controller_rejection_restores_capacity(self):
        error=subprocess.CalledProcessError(1,['sbatch'],stderr='sbatch: error: Batch job submission failed: Invalid partition name specified')
        with mock.patch.object(d,'allocation_rows',return_value=self.allocations(3)), \
             mock.patch.object(d.subprocess,'check_output',side_effect=error),mock.patch.object(d.subprocess,'run') as change:
            d.run(self.plan)
        self.assertEqual(change.call_args.args[0][-1],'ArrayTaskThrottle=4')
        state=json.loads((self.root/'diagnostic-residency-ab/capacity.json').read_text())
        self.assertEqual(state['outcome'],'submission_rejected')

    def test_generic_submission_failed_prefix_with_socket_error_is_ambiguous(self):
        error=subprocess.CalledProcessError(1,['sbatch'],stderr='sbatch: error: Batch job submission failed: Socket timed out on send/recv operation')
        with mock.patch.object(d,'allocation_rows',return_value=self.allocations(3)), \
             mock.patch.object(d.subprocess,'check_output',side_effect=error),mock.patch.object(d.subprocess,'run') as change:
            with self.assertRaises(subprocess.CalledProcessError):d.run(self.plan)
        self.assertEqual([c.args[0][-1] for c in change.call_args_list],['ArrayTaskThrottle=3'])
        with mock.patch.object(d.subprocess,'check_output') as query:
            with self.assertRaisesRegex(AssertionError,'never submit twice'):d.run(self.plan)
        query.assert_not_called()

    def test_long_pending_cancel_race_to_running_keeps_slot_until_terminal(self):
        queue=iter(['999999|PENDING|\n','999999|RUNNING|node4\n',''])
        queries=[];actions=[]
        def query(cmd,**kwargs):
            if cmd[0]=='sbatch':return '999999\n'
            if cmd[0]=='squeue':
                value=next(queue);queries.append(value);return value
            return '999999|COMPLETED|0:0\n'
        def mutate(cmd,**kwargs):
            actions.append(cmd)
            if cmd[-1]=='ArrayTaskThrottle=4':self.assertEqual(len(queries),3)
            return subprocess.CompletedProcess(cmd,0,'','')
        with mock.patch.object(d,'PENDING_WAIT_SECONDS',-1),mock.patch.object(d,'allocation_rows',return_value=self.allocations(3)), \
             mock.patch.object(d.subprocess,'check_output',side_effect=query),mock.patch.object(d.subprocess,'run',side_effect=mutate):
            d.run(self.plan)
        self.assertEqual([x for x in actions if x[0]=='scancel'],[['scancel','999999']])

    def test_finished_array_errors_accept_only_verified_shared_limit(self):
        error=subprocess.CalledProcessError(1,['scontrol'],stderr='194482_40,42: Job has already finished')
        with mock.patch.object(d.subprocess,'run',side_effect=error):
            self.assertEqual(d.update_throttle(self.root,'194482',3,['scontrol']),'verified')
        evidence=json.loads((self.root/'throttle-3-operation.json').read_text())
        self.assertEqual(evidence['returncode'],1)
        with mock.patch.object(d.subprocess,'run',side_effect=error),mock.patch.object(d,'throttle',side_effect=AssertionError('still4')):
            with self.assertRaisesRegex(AssertionError,'still4'):d.update_throttle(self.root,'194482',3,['scontrol'])


if __name__=='__main__':unittest.main()
