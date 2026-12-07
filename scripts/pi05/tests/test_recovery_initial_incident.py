import json
import os
from unittest import TestCase, main
from unittest.mock import patch

import recovery_initial_incident as initial
from test_recovery_incident import IncidentTests, LOG
from queue_train import atomic, read


class InitialIncidentTests(TestCase):
    def setUp(self):
        IncidentTests.setUp(self)
        old=self.worker;self.worker=old.with_name('episode_0000');old.rename(self.worker)
        old_log=self.log;self.log=self.worker.with_suffix('.log');old_log.rename(self.log)
        self.trace=[{**x,'episode_seed':10000} for x in self.trace[:70]]
        (self.worker/'trace.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in self.trace))
        (self.result.parent/'progress.json').unlink()
        atomic(self.result.parent/'failure.json',{'completed_episodes':0,'requested_episodes':50,'complete':False,
            'error':f'Worker episode 0 PID 123 failed with exit 1; see {self.log}'})

    def record(self):
        return initial.record(self.plan_path,'194482',21)

    def test_old_entry_reproduces_missing_progress_and_new_entry_preserves_absence(self):
        with self.assertRaises(FileNotFoundError):initial.legacy.record(self.plan_path,'194482',21)
        stopped=(self.out/'stopped.json').read_bytes()
        path=self.record();value=initial.validate_initial(path,self.plan_path,self.contract)
        self.assertEqual(value['schema'],2);self.assertEqual(value['completed_partial_episodes'],0)
        self.assertEqual(value['diagnosis']['attempted_step'],71);self.assertEqual(len(value['files_sha256']),10)
        self.assertEqual((path.parent/'stopped.original.json').read_bytes(),stopped)
        self.assertFalse((self.result.parent/'progress.json').exists())

    def test_existing_progress_or_nonzero_partial_rejected(self):
        progress=self.result.parent/'progress.json';atomic(progress,{'completed_episodes':0})
        with self.assertRaisesRegex(AssertionError,'Only absent initial'):self.record()
        progress.unlink();failure=read(self.result.parent/'failure.json');failure['completed_episodes']=1
        atomic(self.result.parent/'failure.json',failure)
        with self.assertRaises(AssertionError):self.record()

    def test_other_signature_or_completed_result_rejected(self):
        self.log.write_text(LOG.replace('ErrorDeviceLost','otherError'))
        with self.assertRaises(AssertionError):self.record()
        self.log.write_text(LOG);atomic(self.result,{'success_rate':0})
        with self.assertRaisesRegex(AssertionError,'score'):self.record()

    def test_evidence_change_and_new_progress_rejected(self):
        path=self.record();progress=self.result.parent/'progress.json';atomic(progress,{})
        with self.assertRaisesRegex(AssertionError,'absence changed'):
            initial.validate_initial(path,self.plan_path,self.contract)
        progress.unlink();self.log.write_text(LOG+'changed')
        with self.assertRaisesRegex(AssertionError,'evidence changed'):
            initial.validate_initial(path,self.plan_path,self.contract)

    def test_dispatch_delegates_both_versions_and_restores_validator(self):
        path=self.record();old=self.out/'old.json';atomic(old,{'schema':1})
        original=initial.legacy.validate_incident
        def dispatch(plan,placement,incidents):
            self.assertEqual(initial.legacy.validate_incident(path,plan,self.contract)['schema'],2)
            initial.legacy.validate_incident(old,plan,self.contract)
        with patch.object(initial.legacy,'validate_incident',return_value={'old':True}) as legacy_validate, \
             patch.object(initial.placement,'dispatch',side_effect=dispatch):
            initial.dispatch(self.plan_path,self.out/'placement-node2.json',[old,path])
            self.assertIs(initial.legacy.validate_incident,legacy_validate)
            legacy_validate.assert_called_once_with(old,self.plan_path,self.contract)
        self.assertIs(initial.legacy.validate_incident,original)


if __name__=='__main__':main()
