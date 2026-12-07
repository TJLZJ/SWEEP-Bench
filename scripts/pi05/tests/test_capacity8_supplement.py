import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import capacity8 as c


class SupplementTests(unittest.TestCase):
    def setUp(self):
        base=Path('.tmp/capacity8-supplement-tests');base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);(self.root/'startup-replacement-v2').mkdir();(self.root/'submissions').mkdir()
        self.history=[{'job_id':202583,'sequence':1,'status':'failed','slurm':['FAILED','0:9']},
                      {'job_id':204843,'sequence':2,'status':'failed','slurm':['FAILED','124:0']},
                      {'job_id':206477,'sequence':3,'status':'complete'}]
        self.state={'status':'complete','routes':{'454':copy.deepcopy(self.history)}}
        self.profile={'contract_id':c.REFLEX_CID,'profile_id':'reviewed','wrapper_sha256':'wrapper',
                      'target_index':454,'max_submissions':3,'max_effective_evaluations':2,
                      'expected_history':copy.deepcopy(self.history[:2])}
        self.write('startup-replacement-v2/profile.json',self.profile)
        self.psha=c.frozen.sha(self.root/'startup-replacement-v2/profile.json')
        self.write('startup-replacement-v2/review.json',{'contract_id':c.REFLEX_CID,'status':'passed',
                   'profile_sha256':self.psha,'profile_id':'reviewed'})
        self.rsha=c.frozen.sha(self.root/'startup-replacement-v2/review.json')
        for key,value in [('SUPPLEMENT_PROFILE_SHA',self.psha),('SUPPLEMENT_REVIEW_SHA',self.rsha)]:
            patch=mock.patch.object(c,key,value);patch.start();self.addCleanup(patch.stop)
        self.receipts=[{'sequence':x['sequence'],'job_id':x['job_id'],'indices':[454]} for x in self.history]
        self.receipts[-1].update(startup_replacement_id='reviewed',placement_wrapper_sha256='wrapper',
            placement_exclude_nodes=['node2','node4'],budget_supplement={'index':454,'max_submissions':3,'max_effective_evaluations':2},
            command=['sbatch','--exclude=node2,node4','--array=454%4'],
            recovery_supplement_sha256=self.psha,recovery_supplement_review_sha256=self.rsha)
        self.write('submissions/003-receipt.json',self.receipts[-1])
        self.write('submissions/003-intent.json',{k:v for k,v in self.receipts[-1].items() if k!='job_id'})
        self.write('recovery-state.json',self.state)
        self.report={'schema':1,'contract_id':c.REFLEX_CID,'supplement_id':'reviewed','status':'verified','state_status':'complete',
                     'state_sha256':c.frozen.sha(self.root/'recovery-state.json'),'supplement_sha256':self.psha,
                     'review_sha256':self.rsha,'total_submissions':3,'target_index':454,
                     'effective_evaluation_attempts_upper_bound':2,'zero_start_allocation':'202583_454',
                     'other_cells_with_more_than_two_submissions':[],'history':copy.deepcopy(self.history),
                     'selected_attempt':copy.deepcopy(self.history[-1])}
        self.write('startup-replacement-budget.json',self.report)
        self.acceptance={'budget_supplement':{'target_index':454,'max_submissions':3,'max_effective_evaluations':2,
            'profile_sha256':self.psha,'review_sha256':self.rsha,'verified':True,
            'budget_report_sha256':c.frozen.sha(self.root/'startup-replacement-budget.json'),
            'replacement_intent_sha256':c.frozen.sha(self.root/'submissions/003-intent.json'),
            'replacement_receipt_sha256':c.frozen.sha(self.root/'submissions/003-receipt.json')}}

    def write(self,name,value):
        (self.root/name).write_text(json.dumps(value))

    def proof(self):return c.startup_budget_proof(self.root,self.state,self.acceptance,self.receipts)

    def test_exact_reviewed_exception_is_bound_into_completion_proof(self):
        self.assertEqual([p.name for p in self.proof()],['profile.json','review.json','startup-replacement-budget.json'])

    def test_stale_state_budget_or_final_acceptance_cannot_pass(self):
        for key,value in [('status','uncertain_submission'),('state_status','paused'),('state_sha256','old')]:
            self.write('startup-replacement-budget.json',{**self.report,key:value})
            with self.assertRaises(AssertionError):self.proof()
        self.write('startup-replacement-budget.json',self.report)
        self.acceptance['budget_supplement']['budget_report_sha256']='old'
        with self.assertRaises(AssertionError):self.proof()

    def test_fourth_submission_or_another_cells_third_is_rejected(self):
        self.state['routes']['454'].append({'job_id':999,'sequence':4,'status':'complete'})
        with self.assertRaises(AssertionError):self.proof()
        self.state['routes']['454'].pop()
        self.state['routes']['455']=[{}, {}, {}]
        with self.assertRaises(AssertionError):self.proof()

    def test_original_failure_history_cannot_be_removed_or_rewritten(self):
        self.state['routes']['454'][0]['slurm']=['COMPLETED','0:0']
        with self.assertRaisesRegex(AssertionError,'Original failures'):self.proof()

    def test_all_later_receipts_must_bind_both_reviewed_shas(self):
        later={'sequence':4,'job_id':206500,'indices':[500],
               'recovery_supplement_sha256':self.psha,'recovery_supplement_review_sha256':self.rsha}
        self.state['routes']['500']=[{'job_id':206500,'sequence':4,'status':'complete'}]
        self.receipts.append(later)
        self.proof()
        for key in ('recovery_supplement_sha256','recovery_supplement_review_sha256'):
            old=later[key];later[key]='wrong'
            with self.assertRaises(AssertionError):self.proof()
            later[key]=old

    def test_unrepresented_receipt_or_missing_first_submission_is_rejected(self):
        self.receipts.append({'sequence':4,'job_id':888,'indices':[454]})
        with self.assertRaisesRegex(AssertionError,'represented'):self.proof()
        self.receipts.pop();self.receipts.pop(0)
        with self.assertRaises(AssertionError):self.proof()

    def test_sealed_profile_and_review_cannot_be_swapped(self):
        for name in ('profile.json','review.json'):
            path=self.root/'startup-replacement-v2'/name;old=path.read_bytes();path.write_bytes(old+b' ')
            with self.assertRaises(AssertionError):self.proof()
            path.write_bytes(old)


if __name__=='__main__':unittest.main()
