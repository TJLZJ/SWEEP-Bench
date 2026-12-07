import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import recovery_placement as placement
from queue_train import atomic, read


def info(state='PENDING', exclusions='', node=''):
    fields = {**placement.FIXED, 'ArrayJobId': '194482', 'ArrayTaskId': '42',
              'UserId': f'test({os.getuid()})', 'JobState': state, 'ExcNodeList': exclusions,
              'NodeList': node, 'Comment': 'sweep-recovery-plan-frozen'}
    return {'fields': fields, 'raw': ' '.join(f'{k}={v}' for k, v in fields.items())}


class PlacementTests(unittest.TestCase):
    def setUp(self):
        scratch = placement.frozen.ROOT / '.tmp/recovery-placement-tests'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch);self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name);self.out = self.root / 'recovery-v1';self.out.mkdir()
        self.plan = self.out / 'plan.json';atomic(self.plan, {'original': 'immutable'})
        self.policy = self.out / 'placement-node2.json'
        self.evidence = self.root / 'evidence.json';atomic(self.evidence, {'real_failure': 'retained'})
        atomic(self.root / 'contract.json', {'frozen': True})
        self.contract = {'output': str(self.root)}
        self.value = {'schema': 1, 'source_sha256': placement.identity(),
                      'plan_sha256': placement.frozen.sha(self.plan), 'exclude_nodes': ['node2'],
                      'retry_attempt': 2, 'max_new_attempts': 2, 'concurrency': 4,
                      'evidence_sha256': {str(self.evidence): placement.frozen.sha(self.evidence)}}
        atomic(self.policy, self.value)
        self.addCleanup(patch.stopall)
        patch.object(placement.frozen, 'validate_plan', return_value=({}, self.contract)).start()
        self.audit = self.out / 'pending-node2-exclusion';self.audit.mkdir()
        self.change = {'index': 42, 'logical_job_id': '194482_42', 'before': info(),
                       'old_excluded': [], 'new_excluded': ['node2'],
                       'command': ['scontrol', 'update', 'JobId=194482_42', 'ExcNodeList=node2']}

    def test_second_attempt_exclusion_and_budget_are_bound_to_intent_receipt(self):
        original = Mock()
        with patch.object(placement.subprocess, 'check_output', return_value='199999\n') as submit:
            self.assertEqual(placement.submit(self.plan, self.contract, 2, [21, 33], self.policy, original), '199999')
            self.assertEqual(placement.submit(self.plan, self.contract, 2, [21, 33], self.policy, original), '199999')
            self.assertEqual(submit.call_count, 1)
            args = submit.call_args.args[0]
            for flag in ('--exclude=node2', '--gres=gpu:1', '--array=21,33%4', '--no-requeue', '--cpus-per-task=8', '--mem=64G'):
                self.assertIn(flag, args)
            intent = read(self.out / 'batch-2/intent.json');receipt = read(self.out / 'batch-2/receipt.json')
            self.assertEqual(intent['command'], args)
            self.assertEqual(intent['placement_sha256'], placement.frozen.sha(self.policy))
            self.assertEqual(receipt['placement_sha256'], intent['placement_sha256'])
            self.assertEqual(receipt['exclude_nodes'], ['node2'])
        original.assert_not_called()
        with self.assertRaises(AssertionError):
            placement.submit(self.plan, self.contract, 3, [21], self.policy, original)

    def test_first_batch_uses_existing_submission_and_unknown_receipt_fails_closed(self):
        original = Mock(return_value='194482')
        self.assertEqual(placement.submit(self.plan, self.contract, 1, [42], self.policy, original), '194482')
        original.assert_called_once_with(self.plan, self.contract, 1, [42])
        with patch.object(placement.subprocess, 'check_output', side_effect=subprocess.TimeoutExpired('sbatch', 120)) as submit:
            with self.assertRaises(subprocess.TimeoutExpired):
                placement.submit(self.plan, self.contract, 2, [21], self.policy, original)
            with self.assertRaisesRegex(AssertionError, 'Ambiguous submission'):
                placement.submit(self.plan, self.contract, 2, [21], self.policy, original)
            self.assertEqual(submit.call_count, 1)

    def test_policy_cannot_change_budget_or_node_and_evidence_is_rechecked(self):
        placement.validate(self.policy, self.plan)
        for key, value in [('max_new_attempts', 3), ('concurrency', 5), ('exclude_nodes', ['node3'])]:
            atomic(self.policy, {**self.value, key: value})
            with self.assertRaises(AssertionError):placement.validate(self.policy, self.plan)
        atomic(self.policy, self.value);self.evidence.write_text('changed')
        with self.assertRaises(AssertionError):placement.validate(self.policy, self.plan)

    def test_job_parser_enforces_owner_array_and_unchanged_resources(self):
        with patch.object(placement.subprocess, 'check_output', return_value=info()['raw']):
            self.assertEqual(placement.job_info('194482', 42)['fields']['JobState'], 'PENDING')
        for key, value in [('UserId', 'other(999999)'), ('ArrayTaskId', '43'), ('NumCPUs', '16'), ('ArrayTaskThrottle', '5')]:
            fields = {**info()['fields'], key: value}
            raw = ' '.join(f'{k}={v}' for k, v in fields.items())
            with patch.object(placement.subprocess, 'check_output', return_value=raw):
                with self.assertRaises(AssertionError):placement.job_info('194482', 42)

    def hostnames(self, value):
        return [] if value in ('', '(null)') else value.split(',')

    def test_pending_update_is_exact_field_only_and_recorded_once(self):
        after = info(exclusions='node2')
        with patch.object(placement, 'job_info', side_effect=[info(), after]), \
             patch.object(placement, 'hostnames', side_effect=self.hostnames), \
             patch.object(placement.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')) as update:
            result = placement.apply_one(self.change, '194482', self.audit)
            self.assertEqual(result['status'], 'updated')
            self.assertEqual(update.call_args.args[0], self.change['command'])
            self.assertEqual(placement.apply_one(self.change, '194482', self.audit), result)
            self.assertEqual(update.call_count, 1)
        self.assertEqual(read(self.audit / '194482_42/intent.json')['before'], info())

    def test_running_is_skipped_and_pending_to_running_race_is_rejected_without_touch(self):
        with patch.object(placement, 'job_info', return_value=info('RUNNING', node='node2')), \
             patch.object(placement.subprocess, 'run') as update:
            result = placement.apply_one(self.change, '194482', self.audit)
            self.assertEqual(result['status'], 'skipped_not_pending');update.assert_not_called()
        other = self.out / 'race';other.mkdir()
        with patch.object(placement, 'job_info', side_effect=[info(), info('RUNNING', node='node2')]), \
             patch.object(placement, 'hostnames', side_effect=self.hostnames), \
             patch.object(placement.subprocess, 'run', return_value=subprocess.CompletedProcess([], 1, '', 'Job is no longer pending')) as update:
            result = placement.apply_one(self.change, '194482', other)
            self.assertEqual(result['status'], 'skipped_race_left_pending')
            update.assert_called_once()
            self.assertEqual(result['after']['fields']['NodeList'], 'node2')

    def test_ambiguous_or_changed_placement_never_blindly_reapplies(self):
        with patch.object(placement, 'job_info', return_value=info(exclusions='node4')), \
             patch.object(placement, 'hostnames', side_effect=self.hostnames), \
             patch.object(placement.subprocess, 'run') as update:
            with self.assertRaisesRegex(AssertionError, 'changed since snapshot'):
                placement.apply_one(self.change, '194482', self.audit)
            update.assert_not_called()
        with patch.object(placement, 'job_info', return_value=info()), \
             patch.object(placement, 'hostnames', side_effect=self.hostnames), \
             patch.object(placement.subprocess, 'run', side_effect=subprocess.TimeoutExpired('scontrol', 30)) as update:
            with self.assertRaises(subprocess.TimeoutExpired):placement.apply_one(self.change, '194482', self.audit)
            with self.assertRaisesRegex(AssertionError, 'Uncertain prior update'):
                placement.apply_one(self.change, '194482', self.audit)
            self.assertEqual(update.call_count, 1)

    def test_node_list_mutation_or_allocation_on_excluded_node_is_rejected(self):
        change = {**self.change, 'command': ['scontrol', 'update', 'JobId=194482_42', 'NodeList=node2']}
        with self.assertRaises(AssertionError):placement.apply_one(change, '194482', self.audit)
        with patch.object(placement, 'job_info', side_effect=[info(), info('RUNNING', exclusions='node2', node='node2')]), \
             patch.object(placement, 'hostnames', side_effect=self.hostnames), \
             patch.object(placement.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')):
            with self.assertRaisesRegex(AssertionError, 'excluded node'):
                placement.apply_one(self.change, '194482', self.audit)


if __name__ == '__main__':unittest.main()
