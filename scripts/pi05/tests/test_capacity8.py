import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import capacity8 as c


class CapacityTests(unittest.TestCase):
    def setUp(self):
        base=Path('.tmp/capacity8-tests');base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base);self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.plan=self.root/'plan.json';self.plan.write_text('{"missing_indices":[1,2]}')
        # This fixture exercises the unchanged 432-cell/core acceptance contract;
        # the independent supplemental boundary has realistic fixtures below.
        patch=mock.patch.object(c,'startup_budget_proof',return_value=[])
        self.budget_gate=patch.start();self.addCleanup(patch.stop)

    def reflex(self):
        root=self.root/'reflex';root.mkdir();(root/'submissions').mkdir()
        parent=self.root/'parent';parent.mkdir();(parent/'submissions').mkdir()
        models={};mapping={};matrix=[];routes={};summary=[]
        configurations={'ball_catching':[10,30,50],'ball_throwing':[30,50],
                        'conveyor_belt_pick_and_place':[10,30,50],'rolling_ball_interception':[30,50],
                        'rotating_peg_insertion':[30,50],'whack_a_mole':[10,30,50]}
        for task,horizons in configurations.items():
            protocol=c.REFLEX_NEW_PROTOCOL if task in ('rotating_peg_insertion','whack_a_mole') else c.REFLEX_PROTOCOL
            for h in horizons:
                key=f'{task}:h{h}';models[key]={'task':task,'H':h,'checkpoint_id':key};mapping[key]=protocol
                for e in (x for x in (3,10,30,50) if x<=h):
                    for mode in ('sync','async','rtc'):
                        summary.append({'episodes':150,'protocol_id':protocol,'checkpoint_id':key,'H':h,'E':e,'mode':mode,
                                        'per_eval_seed':[{'seed':seed,'episodes':50} for seed in (10000,20000,30000)]})
                        for seed in (10000,20000,30000):
                            i=len(matrix);matrix.append({'task':task,'H':h,'E':e,'mode':mode,'seed':seed,'episodes':50})
                            result=root/f'result-{i}.json';result.write_text('{}');sha=c.frozen.sha(result)
                            routes[str(i)]={'job_id':10 if protocol==c.REFLEX_PROTOCOL else 11,'status':'complete',
                                'episodes':50,'videos':50,'slurm':['COMPLETED','0:0'],'result':str(result),
                                'result_sha256':sha,'artifact_sha256':{'results.json':sha,**{str(n):'a'*64 for n in range(53)}}}
        contract={'schema':2,'contract_id':c.REFLEX_CID,'parent_contract_id':c.PARENT_CID,'parent_folder':str(parent),
                  'eval_protocol':{'protocol_id':c.REFLEX_NEW_PROTOCOL},'inherited_protocol':{'protocol_id':c.REFLEX_PROTOCOL},
                  'models':models,'model_protocols':mapping,'indices':list(range(432)),'matrix':{'cells':matrix},
                  'bootstrap_routes':{i:r for i,r in routes.items() if mapping[f"{matrix[int(i)]['task']}:h{matrix[int(i)]['H']}"]==c.REFLEX_PROTOCOL}}
        state={'schema':2,'contract_id':c.REFLEX_CID,'status':'complete','aggregated_episodes':21600,
               'aggregated_models':list(models),'routes':{i:[copy.deepcopy(r)] for i,r in routes.items()}}
        accepted={'contract_id':c.REFLEX_CID,'parent_contract_id':c.PARENT_CID,'cells':routes}
        groups={'contract_id':c.REFLEX_CID,'model_protocols':mapping,'models':list(models),'episodes':21600,'groups':{}}
        for protocol,(cells,episodes) in c.REFLEX_GROUPS.items():
            path=root/'protocol-groups'/protocol/'summary.json';path.parent.mkdir(parents=True)
            path.write_text(json.dumps([x for x in summary if x['protocol_id']==protocol]))
            groups['groups'][protocol]={'cells':cells,'episodes':episodes,'summary':str(path),'sha256':c.frozen.sha(path)}
        acceptance={'schema':1,'contract_id':c.REFLEX_CID,'status':'passed','models':15,'cells':432,'episodes':21600,
                    'verification':{'unique_resolved_result_paths':432,'strict_task_all_h_e_mode_initial_pairing':True,
                        'all_artifacts_verified':True,'parent_and_new_receipts_unambiguous':True,'all_historical_jobs_offqueue':True,
                        'protocol_groups':[{'protocol_id':p,'cells':v[0],'episodes':v[1]} for p,v in c.REFLEX_GROUPS.items()]}}
        for name,value in [('contract.json',contract),('recovery-state.json',state),('accepted-routes.json',accepted),
                           ('summary.json',summary),('aggregation-protocols.json',groups),('final-acceptance.json',acceptance)]:
            (root/name).write_text(json.dumps(value))
        (root/'summary.csv').write_text('fixture\n')
        (parent/'recovery-state.json').write_text(json.dumps({'contract_id':c.PARENT_CID,'status':'paused','routes':{'0':[{'job_id':10}]}}))
        for folder,cid,job in ((parent,c.PARENT_CID,10),(root,c.REFLEX_CID,11)):
            intent={'contract_id':cid,'indices':[0]}
            (folder/'submissions/000-intent.json').write_text(json.dumps(intent))
            (folder/'submissions/000-receipt.json').write_text(json.dumps({**intent,'job_id':job}))
        self.seal(root)
        return root

    def seal(self,root):
        path=root/'recovery-state.json';state=json.loads(path.read_text())
        state['aggregation_snapshot_sha256']={n:c.frozen.sha(root/n) for n in
            ('summary.json','summary.csv','accepted-routes.json','aggregation-protocols.json')}
        path.write_text(json.dumps(state))
        path=root/'final-acceptance.json';acceptance=json.loads(path.read_text())
        acceptance['snapshot_files_sha256']={n:c.frozen.sha(root/n) for n in
            ('contract.json','recovery-state.json','summary.json','summary.csv','accepted-routes.json','aggregation-protocols.json')}
        path.write_text(json.dumps(acceptance))

    def test_requires_fifteen_models_21600_and_independent_acceptance(self):
        root=self.reflex();proof=c.reflex_proof(root);self.assertEqual(proof['episodes'],21600)
        self.budget_gate.assert_called_once()
        p=root/'recovery-state.json';state=json.loads(p.read_text());state['status']='evaluating';p.write_text(json.dumps(state))
        with self.assertRaises(AssertionError):c.reflex_proof(root)

    def test_partial_review_summary_or_route_cannot_release_capacity(self):
        root=self.reflex()
        for name,modify in [('final-acceptance.json',lambda v:v.update(status='pending')),
                            ('summary.json',lambda v:v[0].update(episodes=149)),
                            ('accepted-routes.json',lambda v:v['cells']['0'].update(status='failed'))]:
            path=root/name;original=path.read_text();value=json.loads(original);modify(value);path.write_text(json.dumps(value))
            with self.assertRaises(AssertionError):c.reflex_proof(root)
            path.write_text(original)

    def test_unfinished_predecessor_or_missing_explicit_enable_never_mutates(self):
        with mock.patch.object(c.subprocess,'run') as mutation:
            with self.assertRaises(AssertionError):c.enable(self.plan,'')
            with mock.patch.object(c.frozen,'validate_plan'),mock.patch.object(c.placement,'validate'), \
                 mock.patch.object(c,'reflex_proof',side_effect=FileNotFoundError):
                with self.assertRaises(FileNotFoundError):c.enable(self.plan,'root approved later')
        mutation.assert_not_called()

    def test_stale_passed_acceptance_rejects_changed_summary_with_same_counts(self):
        root=self.reflex();path=root/'summary.json';rows=json.loads(path.read_text())
        rows[0]['success_rate']=0.99;path.write_text(json.dumps(rows))
        with self.assertRaisesRegex(AssertionError,'Stale independent acceptance'):c.reflex_proof(root)

    def test_duplicate_result_paths_rejected_even_with_new_acceptance_hashes(self):
        root=self.reflex()
        for name in ('accepted-routes.json','recovery-state.json','contract.json'):
            path=root/name;v=json.loads(path.read_text())
            if name=='accepted-routes.json':v['cells']['1']['result']=v['cells']['0']['result']
            elif name=='recovery-state.json':v['routes']['1'][-1]['result']=v['routes']['0'][-1]['result']
            else:v['bootstrap_routes']['1']['result']=v['bootstrap_routes']['0']['result']
            path.write_text(json.dumps(v))
        self.seal(root)
        with self.assertRaisesRegex(AssertionError,'Duplicate resolved result'):c.reflex_proof(root)

    def test_mixed_task_protocol_and_missing_new_group_rejected(self):
        root=self.reflex();path=root/'summary.json';rows=json.loads(path.read_text())
        rows[-1]['protocol_id']=c.REFLEX_PROTOCOL;path.write_text(json.dumps(rows));self.seal(root)
        with self.assertRaises(AssertionError):c.reflex_proof(root)

    def test_parent_or_new_ambiguous_submission_rejected(self):
        root=self.reflex()
        for folder in (root,self.root/'parent'):
            path=folder/'submissions/000-receipt.json';content=path.read_bytes();path.unlink()
            with self.assertRaisesRegex(AssertionError,'Ambiguous Reflex submission'):c.reflex_proof(root)
            path.write_bytes(content)

    def test_all_active_gpu_allocations_and_reflex_pending_are_checked(self):
        rows=[[f'20_{i}','sweep','RUNNING','gres/gpu:1','node3'] for i in range(8)]
        self.assertEqual(c.budget(rows,{'20'},{'10'}),8)
        for extra in (['20_9','sweep','RUNNING','gres/gpu:1','node4'],['10_1','reflex-r','PENDING','gres/gpu:1',''],
                      ['30','other','RUNNING','gres/shard:2','node3']):
            with self.assertRaises(AssertionError):c.budget(rows+[extra],{'20'},{'10'})

    def test_accounting_missing_or_nonterminal_predecessor_is_not_completion(self):
        for text in ('10_1|RUNNING|0:0\n','', '11_1|COMPLETED|0:0\n'):
            with mock.patch.object(c.subprocess,'check_output',return_value=text):
                with self.assertRaises(AssertionError):c.terminal_reflex(['10'])

    def test_no_receipt_means_no_capacity_override(self):
        path=self.root/'batch-1';path.mkdir();(path/'intent.json').write_text('{}')
        with self.assertRaisesRegex(AssertionError,'Unknown submission'):c.receipts(self.plan)
        receipt={'job_id':'20','indices':[1,2],'plan_sha256':c.frozen.sha(self.plan)}
        (path/'receipt.json').write_text(json.dumps(receipt))
        self.assertEqual(set(c.receipts(self.plan)),{'20'})

    def test_new_array_before_receipt_is_read_only_waiting(self):
        with self.assertRaises(c.AwaitingReceipt):
            c.budget([['21_1','sweep-recovery-token-2','RUNNING','gres/gpu:1','node3']],{'20'},{'10'})

    def test_second_receipt_new_placement_requires_bound_sidecar(self):
        import recovery_retry_placement as retry
        self.binding();old=self.root/'placement-node2.json';old.write_text('{}')
        sidecar=self.root/'retry-placement-node45.json';sidecar.write_text('{}')
        path=self.root/'batch-2';path.mkdir()
        receipt={'job_id':'21','indices':[1],'plan_sha256':c.frozen.sha(self.plan),
                 'placement_sha256':c.frozen.sha(old),'exclude_nodes':['node2','node3'],'partition':'gpu',
                 'retry_placement_sha256':c.frozen.sha(sidecar),'retry_placement_entry_sha256':retry.identity()}
        target=path/'receipt.json';target.write_text(json.dumps(receipt))
        with mock.patch.object(retry,'validate') as validate:
            self.assertEqual(set(c.receipts(self.plan)),{'20','21'})
            validate.assert_called_once_with(sidecar,self.plan)
            for key,value in [('retry_placement_sha256','wrong'),('retry_placement_entry_sha256','wrong'),('exclude_nodes',['node2'])]:
                target.write_text(json.dumps({**receipt,key:value}))
                with self.assertRaises(AssertionError):c.receipts(self.plan)

    def binding(self):
        path=self.root/'batch-1';path.mkdir();receipt={'job_id':'20','indices':[1,2],'plan_sha256':c.frozen.sha(self.plan)}
        p=path/'receipt.json';p.write_text(json.dumps(receipt))
        (self.root/'capacity8').mkdir()
        return {'path':str(p),'sha256':c.frozen.sha(p),'receipt':receipt}

    def snap(self,throttle,node='node3'):
        return {'raw':str(throttle),'rows':[{'ArrayTaskId':'1','ArrayTaskThrottle':str(throttle),
                'JobState':'RUNNING','NodeList':node,'StartTime':'fixed','ExcNodeList':'node2'}]}

    def test_verified_override_is_durable_reused_and_never_submits(self):
        binding=self.binding();auth={'reflex':{'job_ids':['10']}}
        with mock.patch.object(c,'array_snapshot',side_effect=[self.snap(4),self.snap(8)]), \
             mock.patch.object(c,'queue_rows',return_value=[]),mock.patch.object(c,'receipts',return_value={'20':binding}), \
             mock.patch.object(c.subprocess,'run',return_value=subprocess.CompletedProcess([],1,'','finished subtask')) as mutation:
            c.apply('20',binding,self.plan,auth)
        self.assertEqual(mutation.call_args.args[0],['scontrol','update','JobId=20','ArrayTaskThrottle=8'])
        with mock.patch.object(c,'array_snapshot',return_value=self.snap(8)),mock.patch.object(c.subprocess,'run') as mutation:
            c.apply('20',binding,self.plan,auth)
        mutation.assert_not_called()

    def test_unverified_update_and_unknown_intent_do_not_repeat(self):
        binding=self.binding();auth={'reflex':{'job_ids':['10']}}
        with mock.patch.object(c,'array_snapshot',return_value=self.snap(4)), \
             mock.patch.object(c.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'','')):
            with self.assertRaises(AssertionError):c.apply('20',binding,self.plan,auth)
        with mock.patch.object(c,'array_snapshot',return_value=self.snap(4)),mock.patch.object(c.subprocess,'run') as mutation:
            with self.assertRaisesRegex(AssertionError,'do not repeat'):c.apply('20',binding,self.plan,auth)
        mutation.assert_not_called()

    def test_changed_running_allocation_is_rejected(self):
        binding=self.binding();auth={'reflex':{'job_ids':['10']}}
        with mock.patch.object(c,'array_snapshot',side_effect=[self.snap(4),self.snap(8,'node5')]), \
             mock.patch.object(c.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'','')):
            with self.assertRaises(AssertionError):c.apply('20',binding,self.plan,auth)

    def test_pause_after_queue_query_does_not_apply(self):
        binding=self.binding();handlers={}
        def queue():
            handlers[c.signal.SIGTERM](c.signal.SIGTERM,None)
            return [['20_1','sweep','RUNNING','gres/gpu:1','node3']]
        with mock.patch.dict(os.environ,{'TMUX':'test'}), \
             mock.patch.object(c.signal,'signal',side_effect=lambda sig,handler:handlers.update({sig:handler})), \
             mock.patch.object(c,'validate_authorization',return_value={'reflex':{'job_ids':['10']}}), \
             mock.patch.object(c,'receipts',return_value={'20':binding}),mock.patch.object(c,'queue_rows',side_effect=queue), \
             mock.patch.object(c,'apply') as apply,mock.patch.object(c.subprocess,'run') as mutation:
            c.observe(self.plan)
        apply.assert_not_called();mutation.assert_not_called()
        self.assertEqual(json.loads((self.root/'capacity8/state.json').read_text())['status'],'paused')

    def test_pause_after_intent_before_mutation_preserves_intent(self):
        binding=self.binding();cancel={'stop':False};original=c.atomic
        def write(path,value):
            original(path,value)
            if path.name=='intent.json':cancel['stop']=True
        with mock.patch.object(c,'array_snapshot',return_value=self.snap(4)),mock.patch.object(c,'atomic',side_effect=write), \
             mock.patch.object(c.subprocess,'run') as mutation:
            with self.assertRaises(InterruptedError):
                c.apply('20',binding,self.plan,{'reflex':{'job_ids':['10']}},lambda:cancel['stop'])
        mutation.assert_not_called();self.assertTrue((self.root/'capacity8/20/intent.json').exists())

    def test_lazy_array_ranges_are_bounded_to_receipt_indices(self):
        self.assertEqual(c.task_indices('1,21,32-33%8','8'),{1,21,32,33})
        for text in ('1-999','-2','2%4','2;evil'):
            with self.assertRaises(AssertionError):c.task_indices(text,'8')


if __name__=='__main__':unittest.main()
