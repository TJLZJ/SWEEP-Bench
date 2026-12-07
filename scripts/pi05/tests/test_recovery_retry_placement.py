from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import recovery_retry_placement as retry
from queue_train import atomic, read


class RetryPlacementTests(unittest.TestCase):
    def setUp(self):
        base=retry.frozen.ROOT/'.tmp/retry-placement-tests';base.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=base);self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.plan=self.root/'plan.json';atomic(self.plan,{'original':True})
        self.old=self.root/'placement-node2.json';atomic(self.old,{'original':True})
        self.sidecar=self.root/'retry-placement-node45.json';atomic(self.sidecar,{'prepared':True})
        atomic(self.root/'contract.json',{'frozen':True});self.contract={'output':str(self.root)}

    def test_partition_exact_membership_required(self):
        with patch.object(retry.subprocess,'check_output',return_value='node2\nnode3\nnode4\nnode5\n'):
            retry.partition_nodes()
        for raw in ('node2\nnode3\nnode4\n','node2\nnode3\nnode4\nnode5\nnode6\n'):
            with patch.object(retry.subprocess,'check_output',return_value=raw):
                with self.assertRaises(AssertionError):retry.partition_nodes()

    def test_second_attempt_records_exclusions_and_reuses_receipt(self):
        original=Mock()
        with patch.object(retry,'validate'),patch.object(retry,'partition_nodes'), \
             patch.object(retry.subprocess,'check_output',return_value='210000\n') as submit:
            self.assertEqual(retry.submit(self.plan,self.contract,2,[21,42,73],self.old,original),'210000')
            self.assertEqual(retry.submit(self.plan,self.contract,2,[21,42,73],self.old,original),'210000')
            submit.assert_called_once();args=submit.call_args.args[0]
            for value in ('--partition=gpu','--exclude=node2,node3','--array=21,42,73%4','--no-requeue','--gres=gpu:1','--mem=64G'):
                self.assertIn(value,args)
            receipt=read(self.root/'batch-2/receipt.json')
            self.assertEqual(receipt['exclude_nodes'],['node2','node3'])
            self.assertEqual(receipt['retry_placement_sha256'],retry.frozen.sha(self.sidecar))
            self.assertEqual(receipt['retry_placement_entry_sha256'],retry.identity())
        original.assert_not_called()

    def test_first_attempt_unchanged_and_third_attempt_rejected(self):
        original=Mock(return_value='194482')
        self.assertEqual(retry.submit(self.plan,self.contract,1,[21],self.old,original),'194482')
        original.assert_called_once_with(self.plan,self.contract,1,[21])
        with self.assertRaises(AssertionError):retry.submit(self.plan,self.contract,3,[21],self.old,original)

    def test_unknown_submission_receipt_never_resubmitted(self):
        with patch.object(retry,'validate'),patch.object(retry,'partition_nodes'), \
             patch.object(retry.subprocess,'check_output',side_effect=subprocess.TimeoutExpired('sbatch',120)) as submit:
            with self.assertRaises(subprocess.TimeoutExpired):retry.submit(self.plan,self.contract,2,[21],self.old,Mock())
            with self.assertRaisesRegex(AssertionError,'Ambiguous'):retry.submit(self.plan,self.contract,2,[21],self.old,Mock())
            submit.assert_called_once()

    def test_configure_rejects_existing_batch2_and_does_not_mutate_slurm(self):
        self.sidecar.unlink();(self.root/'batch-2').mkdir();atomic(self.root/'batch-2/intent.json',{})
        with patch.object(retry.placement,'validate'),patch.object(retry.subprocess,'check_output') as query:
            with self.assertRaises(AssertionError):retry.configure(self.plan)
            query.assert_not_called()
        self.assertFalse(self.sidecar.exists())


if __name__=='__main__':unittest.main()
