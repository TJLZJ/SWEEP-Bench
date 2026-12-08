import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch,Mock

spec=importlib.util.spec_from_file_location('supplement',Path(__file__).with_name('supplement.py'));s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)

class SupplementTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.sdir=self.root/'supplement';self.sdir.mkdir()
        self.patches=[patch.object(s,'S',self.sdir),patch.object(s,'LOCKS',[self.root/f'lock{i}' for i in range(3)])]
        for p in self.patches:p.start()
        for p in s.LOCKS:p.touch()
        for name in ['profile.json','review.json','authorization.json']:s.save(s.S/name,{'fixture':name})
    def tearDown(self):
        for p in self.patches:p.stop()
        self.tmp.cleanup()
    def fake_response(self,text='999\n',code=0):return subprocess.CompletedProcess([],code,text,'')
    def submit(self,response=None,stop=lambda:False):
        with patch.object(s,'live_gate',return_value={'ok':True}),patch.object(s.subprocess,'run',return_value=response or self.fake_response()) as run:
            r=s.submit({}, {},stop)
        return r,run
    def test_budget_exact_array_and_unchanged_worker_command(self):
        c=s.command();self.assertIn('--array=32,33,73,221%4',c);self.assertIn('--exclude=node2,node3',c);self.assertIn('--no-requeue',c)
        self.assertTrue(c[-1].endswith('supplement.py worker'));self.assertNotIn('readback',' '.join(c))
    def test_success_receipt_and_no_second_submit(self):
        receipt,run=self.submit();self.assertEqual(receipt['new_recovery_attempt'],3);run.assert_called_once()
        self.assertEqual(s.validate_receipt(),receipt)
        with self.assertRaises(ValueError):self.submit()
    def test_unknown_and_cancelled_response_never_retried(self):
        for text,code in [('','1'),('Submitted batch job 999',0),('999;cluster',0)]:
            with self.subTest(text=text):
                for p in s.S.glob('*'):
                    if p.name not in ['profile.json','review.json','authorization.json']:p.unlink()
                with self.assertRaises(ValueError):self.submit(self.fake_response(text,code))
                with self.assertRaises(ValueError):self.submit()
                self.assertFalse((s.S/'receipt.json').exists())
    def test_timeout_leaves_intent_and_unknown_without_retry(self):
        with patch.object(s,'live_gate',return_value={}),patch.object(s.subprocess,'run',side_effect=subprocess.TimeoutExpired('sbatch',120)) as run:
            with self.assertRaises(subprocess.TimeoutExpired):s.submit({}, {},lambda:False)
            self.assertTrue((s.S/'submission-unknown.json').exists());self.assertEqual(run.call_count,1)
            with self.assertRaises(ValueError):s.submit({}, {},lambda:False)
            self.assertEqual(run.call_count,1)
    def test_cancel_after_gate_or_intent_does_not_submit(self):
        with patch.object(s,'live_gate',return_value={}),patch.object(s.subprocess,'run') as run:
            with self.assertRaises(ValueError):s.submit({}, {},lambda:True)
            self.assertFalse((s.S/'intent.json').exists());run.assert_not_called()
            flags=[False,True]
            with self.assertRaises(ValueError):s.submit({}, {},lambda:flags.pop(0))
            self.assertTrue((s.S/'intent.json').exists());run.assert_not_called()
    def test_locks_are_real_and_held_through_receipt(self):
        import fcntl
        check=[]
        real=s.save
        def save(path,data):
            if Path(path).name in ['intent.json','receipt.json']:
                for lock in s.LOCKS:
                    with lock.open() as f:
                        with self.assertRaises(BlockingIOError):fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                check.append(Path(path).name)
            real(path,data)
        with s.scheduler_locks(),patch.object(s,'save',side_effect=save):self.submit()
        self.assertEqual(check,['intent.json','receipt.json'])
    def test_accounting_rejects_missing_collapsed_duplicate_active(self):
        row='169476_32|CANCELLED|0:0|x|y|z|00:01:00\n';self.assertEqual(s.parse_accounting(row,{'169476_32'})['169476_32']['state'],'CANCELLED')
        for bad in ['',row+row,row.replace('_32','_[32-33]'),row.replace('CANCELLED','RUNNING')]:
            with self.assertRaises(ValueError):s.parse_accounting(bad,{'169476_32'})
    def test_unique_routes_rejects_duplicate_path_and_extra_target(self):
        route={'index':1,'episodes':50,'result':'/x','artifact_sha256':{'results.json':'a',**{str(i):'b' for i in range(153)}}}
        s.unique_routes({'1':route},{1})
        with self.assertRaises(ValueError):s.unique_routes({'1':route,'2':dict(route,index=2)},{1,2})
        with self.assertRaises(ValueError):s.unique_routes({'1':route},{1,32})
    def test_no_activation_is_default(self):
        (s.S/'authorization.json').unlink()
        with self.assertRaises(FileNotFoundError):s.validate_activation()
    def test_receipt_bound_to_profile_review_authorization_response(self):
        receipt,_=self.submit()
        for name in ['profile.json','review.json','authorization.json','submission-response.json','intent.json']:
            p=s.S/name;old=p.read_bytes();p.write_text('{}')
            with self.assertRaises((ValueError,KeyError)):s.validate_receipt()
            p.write_bytes(old)
    def test_third_failure_retained_no_submit_no_cancel_other_cells(self):
        rf=Mock();receipt={'job_id':'999'};state=[];routes={}
        rows={i:('FAILED','75:0') for i in s.TARGETS}
        s.save(s.S/'receipt.json',receipt)
        with patch.object(s,'job_rows',return_value=rows),patch.object(s,'query',return_value=''),patch.object(s,'state_save',side_effect=lambda x:state.append(copy.deepcopy(x))),patch.object(s,'finalize') as final,patch.object(s,'submit') as submit:
            s.follow({},rf,{},routes,receipt,lambda:False)
        self.assertEqual(state[-1]['status'],'needs_attention');self.assertEqual(len(state[-1]['failed']),4);final.assert_not_called();submit.assert_not_called()
    def test_query_failure_waits_then_pause_keeps_receipt(self):
        receipt={'job_id':'999'};s.save(s.S/'receipt.json',receipt);state=[];flag={'stop':False}
        def nap(_):flag['stop']=True
        with patch.object(s,'job_rows',side_effect=subprocess.TimeoutExpired('sacct',60)),patch.object(s.time,'sleep',side_effect=nap),patch.object(s,'state_save',side_effect=lambda x:state.append(copy.deepcopy(x))):
            s.follow({},Mock(),{},{},receipt,lambda:flag['stop'])
        self.assertEqual([x['status'] for x in state],['waiting_accounting','paused']);self.assertEqual(s.read(s.S/'receipt.json'),receipt)
    def test_mixed_completed_failure_validates_only_complete_whole_cells(self):
        receipt={'job_id':'999'};s.save(s.S/'receipt.json',receipt);rf=Mock();rf.validate_cell.side_effect=lambda c,j,i:{'index':i,'episodes':50}
        rows={32:('COMPLETED','0:0'),33:('FAILED','75:0'),73:('COMPLETED','0:0'),221:('COMPLETED','0:0')};states=[]
        with patch.object(s,'job_rows',return_value=rows),patch.object(s,'query',return_value=''),patch.object(s,'state_save',side_effect=lambda x:states.append(copy.deepcopy(x))):s.follow({},rf,{},{},receipt,lambda:False)
        self.assertEqual(rf.validate_cell.call_count,3);self.assertEqual(set(states[-1]['accepted']),{'32','73','221'});self.assertEqual(states[-1]['status'],'needs_attention')

    def test_worker_enters_only_frozen_original_monitor(self):
        receipt={'job_id':'999'};s.save(s.S/'receipt.json',receipt)
        env={'SLURM_ARRAY_JOB_ID':'999','SLURM_ARRAY_TASK_ID':'32','SLURMD_NODENAME':'node5','SLURM_RESTART_COUNT':'0'}
        with patch.object(s,'validate_activation',return_value={}),patch.object(s,'validate_profile',return_value=({},Mock(),{},{})),patch.object(s,'validate_receipt',return_value=receipt),patch.object(s,'sha',return_value='digest'),patch.dict(os.environ,env),patch.object(s.os,'execv') as execute:
            s.worker();argv=execute.call_args.args[1]
            self.assertEqual(argv[1],str(s.REPO/'scripts/pi05/recovery_monitor.py'));self.assertNotIn('candidate',' '.join(argv))
            for key,value in [('SLURM_ARRAY_TASK_ID','31'),('SLURM_RESTART_COUNT','1'),('SLURMD_NODENAME','node3'),('SLURM_ARRAY_JOB_ID','998')]:
                with patch.dict(os.environ,{key:value}):
                    with self.assertRaises(ValueError):s.worker()
            self.assertEqual(execute.call_count,1)
    def test_final_requires_all_four_and_keeps230_routes(self):
        import types,sys
        routes={str(i):{'index':i,'episodes':50,'result':f'/r/{i}/results.json','artifact_sha256':{'results.json':'x',**{str(j):'y' for j in range(153)}}} for i in range(234) if i not in s.TARGETS}
        new={str(i):{'job_id':'999','index':i,'episodes':50,'result':f'/new/{i}/results.json','artifact_sha256':{'results.json':'x',**{str(j):'y' for j in range(153)}}} for i in s.TARGETS}
        rf=Mock();rf.result_path.side_effect=lambda c,j,i:Path(f'/new/{i}/results.json');receipt={'job_id':'999'};s.save(s.S/'receipt.json',receipt)
        with self.assertRaises(ValueError):s.finalize({},rf,{},routes,{},receipt,{})
        summary={'cells':[{'n':50} for _ in range(234)],'combined_seed_batches':[{'n':150} for _ in range(78)]}
        aggregate=Mock(return_value=summary)
        profile={'history':{'rows':{f'169476_{i}':{'state':'CANCELLED','exit':'0:0','start':'None','elapsed':'00:00:00'} for i in s.TARGETS}}}
        original_publish=s.publish
        def crash(path,data):
            if Path(path).name=='summary.json':raise OSError('crash after routes published')
            return original_publish(path,data)
        with patch.dict(sys.modules,{'summarize':types.SimpleNamespace(aggregate=aggregate)}):
            with patch.object(s,'publish',side_effect=crash):
                with self.assertRaises(OSError):s.finalize(profile,rf,{},routes,new,receipt,{})
            before=(s.S/'final/routes.json').read_bytes();self.assertFalse((s.S/'final/complete.json').exists())
            s.finalize(profile,rf,{},routes,new,receipt,{})
            self.assertEqual(before,(s.S/'final/routes.json').read_bytes())
        saved=s.read(s.S/'final/routes.json');self.assertEqual(len(saved),234)
        self.assertTrue(all(saved[k]==v for k,v in routes.items()));self.assertEqual(rf.preserved.call_count,468)
        self.assertEqual(aggregate.call_args.args[1:],(50,'formal'))
        budget=s.read(s.S/'final/budget-history.json');self.assertTrue(all(len(x)==3 for x in budget['target_new_recovery_submissions'].values()))
        self.assertTrue(all(len(x)==4 for x in budget['target_total_historical_submissions'].values()))
        self.assertEqual(s.read(s.S/'final/complete.json')['status'],'complete_pending_independent_review')
    def test_final_rejects_duplicate_new_paths_and_missing_pooled_group(self):
        # Population gate runs before any output creation, even if the route dictionary has 234 keys.
        routes={str(i):{'index':i,'episodes':50,'result':f'/r/{i}','artifact_sha256':{'results.json':'x',**{str(j):'y' for j in range(153)}}} for i in range(234) if i not in s.TARGETS}
        new={str(i):{'job_id':'999','index':i,'episodes':50,'result':'/same','artifact_sha256':{'results.json':'x',**{str(j):'y' for j in range(153)}}} for i in s.TARGETS}
        rf=Mock();rf.result_path.side_effect=lambda c,j,i:Path(f'/new/{i}/results.json')
        with self.assertRaises(ValueError):s.finalize({},rf,{},routes,new,{'job_id':'999'},{} )
        self.assertFalse((s.S/'final').exists())

    def test_budget_and_scope_cannot_be_widened(self):
        # These gates precede all expensive source/artifact IO and all submission.
        for profile in [{'schema':1,'targets':[32,33,73,221,222]},
                        {'schema':1,'targets':s.TARGETS,'budget':{'parent_max_new_attempts':3}}]:
            (s.S/'profile.json').write_text(json.dumps(profile))
            with self.assertRaises(ValueError):s.validate_profile()
    def test_exact_eight_failure_identity_table(self):
        expected={(j,i):('command_failed',1) if i==73 else ('stalled',75) for j in ('194482','211976') for i in [32,33,73,221]}
        self.assertEqual(s.EXPECTED_FAILURES,expected)
        self.assertNotIn(('999',73),s.EXPECTED_FAILURES)
    def test_unknown_active_accounting_fails_closed(self):
        with patch.object(s,'query',return_value='999_32|ALIEN|0:0\n'):
            with self.assertRaises(ValueError):s.job_rows('999')

    def test_atomic_publish_restart_and_never_overwrite(self):
        out=s.S/'final';out.mkdir()
        first={'routes':'immutable'};s.publish(out/'routes.json',first)
        before=(out/'routes.json').read_bytes()
        with patch.object(s.os,'link',side_effect=OSError('injected crash before publish')):
            with self.assertRaises(OSError):s.publish(out/'summary.json',{'summary':'ok'})
        self.assertFalse((out/'summary.json').exists());self.assertFalse(list(out.glob('.pending-*')))
        s.publish(out/'routes.json',first);s.publish(out/'summary.json',{'summary':'ok'});s.publish(out/'complete.json',{'complete':True})
        self.assertEqual(before,(out/'routes.json').read_bytes())
        with self.assertRaises(ValueError):s.publish(out/'routes.json',{'routes':'different'})
    def test_cached_route_receipt_job_path_drift_rejected(self):
        receipt={'job_id':'999'};s.save(s.S/'receipt.json',receipt)
        rf=Mock();rf.result_path.side_effect=lambda c,j,i:Path(f'/new/{i}/results.json')
        route={'job_id':'999','index':32,'result':'/new/32/results.json'}
        s.validate_new_routes(rf,{}, {'32':route},receipt)
        for change in [{'job_id':'998'},{'result':'/other/results.json'},{'index':33}]:
            with self.assertRaises(ValueError):s.validate_new_routes(rf,{}, {'32':dict(route,**change)},receipt)
        s.save(s.S/'state.json',{'accepted':{'32':route},'failed':{},'receipt_sha256':'bad'})
        with self.assertRaises(ValueError):s.follow({},rf,{},{},receipt,lambda:False)
    def test_original_cancelled_count_requires_no_start(self):
        rows={f'169476_{i}':{'state':'CANCELLED','exit':'0:0','start':'None','elapsed':'00:00:00'} for i in s.TARGETS}
        s.validate_original_cancelled({'rows':rows});rows['169476_32']['start']='2026-12-04T14:10:00'
        with self.assertRaises(ValueError):s.validate_original_cancelled({'rows':rows})

if __name__=='__main__':unittest.main()
