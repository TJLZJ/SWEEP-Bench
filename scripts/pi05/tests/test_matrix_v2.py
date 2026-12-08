"""CPU matrix scope/activation/attempt gates. No scheduler or GPU invocation."""
import copy,json,os,signal,tempfile,unittest
from pathlib import Path
from unittest import mock
import matrix_v2 as m

def fixture(stage):
 cells=[]
 for j,seed in enumerate((10036,) if stage=='pilot' else (10000,20000,30000)):
  for i,(mode,e) in enumerate(m.CONDITIONS):cells.append({'mode':mode,'execute':e,'seed':seed,'episodes':6 if stage=='pilot' else 50,'speed':.4,'backgrounds':'passing','checkpoint':f'/shared/public/jianzhongchen/SWEEP-Bench/pi05/checkpoints/formal/{m.CHECKPOINT}','original_index':None if stage=='pilot' else 216+j*6+i})
 return {'schema':1,'stage':stage,'protocol':{'protocol_id':'new'},'checkpoint_id':m.CHECKPOINT,'training_step':8000,'checkpoint':cells[0]['checkpoint'],'cells':cells,'total_episodes':36 if stage=='pilot' else 900,'max_submissions_per_cell':1,'automatic_retry':False,'original_routes_inherited':False,'output_root':str(Path(m.read_lock()['output_root'])/stage),'resources':{'gpus':1,'cpus':8,'memory':'64G','wall_time':'01:30:00' if stage=='pilot' else '04:00:00','max_concurrency':4,'nodes':['node4','node5'],'no_requeue':True}}
class Tests(unittest.TestCase):
 def test_exact_36_and_900_new_conditions(self):
  with tempfile.TemporaryDirectory(dir=m.ROOT/'.tmp') as td,mock.patch.object(m,'identity',return_value={'protocol_id':'new'}):
   for stage in ('pilot','formal'):
    v=fixture(stage);p=Path(td)/f'{stage}.json';m.write(p,v)
    self.assertEqual(m.validate(p,m.sha(p))['total_episodes'],36 if stage=='pilot' else 900)
 def test_scope_budget_old_identity_and_wrong_route_rejected(self):
  mutations=[lambda v:v['cells'].pop(),lambda v:v['cells'][0].update(seed=10000),lambda v:v.update(protocol={'protocol_id':'old'}),lambda v:v.update(automatic_retry=True),lambda v:v.update(max_submissions_per_cell=2),lambda v:v.update(original_routes_inherited=True),lambda v:v.update(training_step=1000),lambda v:v['resources'].update(max_concurrency=8),lambda v:v.update(output_root='/old/formal'),lambda v:v['cells'][0].update(speed=.125)]
  with tempfile.TemporaryDirectory(dir=m.ROOT/'.tmp') as td,mock.patch.object(m,'identity',return_value={'protocol_id':'new'}):
   for i,change in enumerate(mutations):
    v=fixture('pilot');change(v);p=Path(td)/f'{i}.json';m.write(p,v)
    with self.subTest(i=i),self.assertRaises(ValueError):m.validate(p,m.sha(p))
 def test_no_activation_means_no_process_no_claim(self):
  with mock.patch.object(m,'check_sources'),mock.patch.object(m,'validate',return_value=fixture('pilot')),mock.patch.object(m.subprocess,'check_output') as query,mock.patch.object(m,'run_guarded') as worker:
   with self.assertRaises(ValueError):m.run(Path('/not-needed'),'digest',None,None)
   query.assert_not_called();worker.assert_not_called()
 def test_missing_or_wrong_preparation_and_pilot_review_block_before_gpu(self):
  with tempfile.TemporaryDirectory(dir=m.ROOT/'.tmp') as td,mock.patch.object(m,'check_sources'),mock.patch.object(m.subprocess,'check_output') as query,mock.patch.object(m,'run_guarded') as worker:
   root=Path(td);p=root/'preparation.json';m.write(p,{'status':'passed','protocol_id':'wrong','matrices_sha256':{'pilot':'digest'}})
   a=root/'authorization.json';m.write(a,{'status':'authorized','stage':'pilot','protocol_id':'new','matrix_sha256':'digest','preparation_review':str(p),'preparation_review_sha256':m.sha(p)})
   with mock.patch.object(m,'validate',return_value=fixture('pilot')),self.assertRaisesRegex(ValueError,'Preparation'):m.run(root/'m','digest',a,m.sha(a))
   query.assert_not_called();worker.assert_not_called()
 def test_formal_requires_complete_immutable_pilot_acceptance(self):
  with tempfile.TemporaryDirectory(dir=m.ROOT/'.tmp') as td:
   root=Path(td);v=fixture('formal');lock=m.read_lock();lock['output_root']=str(root)
   pilot=root/'contracts/pilot.json';m.write(pilot,{'stage':'pilot'})
   for name in ('routes','summary'):m.write(root/'pilot'/f'{name}.json',{'sample':name})
   prep=root/'preparation';m.write(prep,{'status':'passed','protocol_id':'new','matrices_sha256':{'formal':'digest'}})
   good={'status':'passed','stage':'pilot','protocol_id':'new','matrix_sha256':m.sha(pilot),'episodes':36,'cells':6,'routes_sha256':m.sha(root/'pilot/routes.json'),'summary_sha256':m.sha(root/'pilot/summary.json')}
   for i,change in enumerate(({}, {'episodes':35},{'protocol_id':'old'},{'routes_sha256':'0'*64},{'status':'partial'})):
    review=root/f'review{i}';m.write(review,{**good,**change})
    auth=root/f'auth{i}';m.write(auth,{'status':'authorized','stage':'formal','protocol_id':'new','matrix_sha256':'digest','preparation_review':str(prep),'preparation_review_sha256':m.sha(prep),'pilot_review':str(review),'pilot_review_sha256':m.sha(review)})
    with mock.patch.object(m,'read_lock',return_value=lock),mock.patch.object(m.subprocess,'check_output') as query,mock.patch.object(m,'run_guarded') as gpu:
     if change:
      with self.assertRaises(ValueError):m.verify_authorization(v,'digest',auth,m.sha(auth))
     else:self.assertIn('pilot_summary',m.verify_authorization(v,'digest',auth,m.sha(auth)))
     query.assert_not_called();gpu.assert_not_called()
   # Missing pilot review cannot implicitly pass even with correct preparation.
   a=m.read(auth);a['pilot_review']=str(root/'absent');auth.write_text(json.dumps(a))
   with mock.patch.object(m,'read_lock',return_value=lock),self.assertRaises(FileNotFoundError):m.verify_authorization(v,'digest',auth,m.sha(auth))
 def test_collect_requires_all_exact_completed_and_rejects_old_job(self):
  valid=''.join(f'999_{i}|COMPLETED|0:0|\n' for i in range(6))
  for text in (valid.replace('999_5|COMPLETED','999_5|FAILED'),valid.splitlines()[0]+'\n',valid.replace('999_5','old_5')):
   with mock.patch.object(m,'validate',return_value=fixture('pilot')),mock.patch.object(m.subprocess,'check_output',return_value=text),self.assertRaisesRegex(ValueError,'terminal'):m.collect(Path('/dummy'),'digest','999')
 def test_cancel_during_validation_starts_no_gpu_child(self):
  with tempfile.TemporaryDirectory(dir=m.ROOT/'.tmp') as td:
   root=Path(td);v=fixture('pilot');v['output_root']=str(root/'pilot')
   p=root/'review';m.write(p,{'status':'passed','protocol_id':'new','matrices_sha256':{'pilot':'digest'}})
   a=root/'auth';m.write(a,{'status':'authorized','stage':'pilot','protocol_id':'new','matrix_sha256':'digest','preparation_review':str(p),'preparation_review_sha256':m.sha(p)})
   def validate(*args):signal.raise_signal(signal.SIGTERM);return v
   with mock.patch.object(m,'check_sources'),mock.patch.object(m,'validate',side_effect=validate),mock.patch.dict(os.environ,SLURM_ARRAY_JOB_ID='999',SLURM_ARRAY_TASK_ID='0',CUDA_VISIBLE_DEVICES='0'),mock.patch.object(m.subprocess,'check_output') as q,mock.patch.object(m,'run_guarded') as worker:
    with self.assertRaises(InterruptedError):m.run(root/'matrix','digest',a,m.sha(a))
    q.assert_not_called();worker.assert_not_called();self.assertFalse((root/'pilot/claims').exists())
 def test_cancel_after_claim_keeps_claim_and_starts_no_gpu_child(self):
  with tempfile.TemporaryDirectory(dir=m.ROOT/'.tmp') as td:
   root=Path(td);v=fixture('pilot');v['output_root']=str(root/'pilot')
   p=root/'review';m.write(p,{'status':'passed','protocol_id':'new','matrices_sha256':{'pilot':'digest'}})
   a=root/'auth';m.write(a,{'status':'authorized','stage':'pilot','protocol_id':'new','matrix_sha256':'digest','preparation_review':str(p),'preparation_review_sha256':m.sha(p)})
   original=m.write
   def write(path,value):
    original(path,value)
    if Path(path).parent.name=='claims':signal.raise_signal(signal.SIGTERM)
   with mock.patch.object(m,'check_sources'),mock.patch.object(m,'validate',return_value=v),mock.patch.dict(os.environ,SLURM_ARRAY_JOB_ID='999',SLURM_ARRAY_TASK_ID='0',CUDA_VISIBLE_DEVICES='0'),mock.patch.object(m,'write',side_effect=write),mock.patch.object(m.subprocess,'check_output') as q,mock.patch.object(m,'run_guarded') as worker:
    with self.assertRaises(InterruptedError):m.run(root/'matrix','digest',a,m.sha(a))
    q.assert_not_called();worker.assert_not_called();self.assertTrue((root/'pilot/claims/0.json').is_file())
 def test_real_collect_restart_and_authorization_evidence(self):
  with tempfile.TemporaryDirectory(dir=m.ROOT/'.tmp') as td:
   root=Path(td);v=fixture('pilot');v['output_root']=str(root/'pilot');v['resource_limits']={'gpu_peak_fraction':.8,'gpu_min_free_mib':4096,'rss_peak_bytes':54975581388}
   matrix=root/'matrix';m.write(matrix,v);digest=m.sha(matrix)
   proof=root/'preparation';m.write(proof,{'status':'passed','protocol_id':'new','matrices_sha256':{'pilot':digest}})
   auth=root/'authorization';m.write(auth,{'status':'authorized','stage':'pilot','protocol_id':'new','matrix_sha256':digest,'preparation_review':str(proof),'preparation_review_sha256':m.sha(proof)})
   for i,cell in enumerate(v['cells']):
    tag=f'999_{i}';out=root/'pilot/evaluations'/f'{tag}-{cell["mode"]}-e{cell["execute"]}-s{cell["seed"]}-v{cell["speed"]}'
    m.write(root/'pilot/claims'/f'{i}.json',{'job':tag,'index':i,'max_submissions':1,'matrix_sha256':digest,'authorization':str(auth),'authorization_sha256':m.sha(auth)})
    audit=root/'pilot/attempts'/tag;m.write(audit/'started.json',{'matrix_sha256':digest,'index':i,'protocol_id':'new','output':str(out)})
    m.write(audit/'exit.json',{'returncode':0})
    (audit/'resources.jsonl').write_text(json.dumps({'gpu_used_mib':10000,'gpu_total_mib':24564,'rss':1000})+'\n')
    m.write(out/'episodes/results.json',{'config':{'inference_mode':cell['mode'],'replan_steps':cell['execute'],'seed':cell['seed'],'requested_episodes':6,'speed':.4,'policy_identity':{'checkpoint_id':m.CHECKPOINT,'training_step':8000}}})
   accounting=''.join(f'999_{i}|COMPLETED|0:0|\n' for i in range(6));summary={'cells':[{'n':6} for _ in range(6)]};original=m.seal
   def crash(path,value):
    if Path(path).name=='summary.json':raise OSError('Simulated interruption after sealed routes')
    original(path,value)
   with mock.patch.object(m,'validate',return_value=v),mock.patch.object(m.subprocess,'check_output',return_value=accounting),mock.patch('summarize.aggregate',return_value=summary):
    with mock.patch.object(m,'seal',side_effect=crash),self.assertRaises(OSError):m.collect(matrix,digest,'999')
    before=m.sha(root/'pilot/routes.json');m.collect(matrix,digest,'999');self.assertEqual(before,m.sha(root/'pilot/routes.json'))
    evidence=m.read(root/'pilot/routes.json')['artifact_sha256'];self.assertEqual(evidence[str(auth)],m.sha(auth));self.assertIn(str(proof),evidence);self.assertIn(str(root/'pilot/claims/0.json'),evidence)
    # Tampering with activation cannot reuse the successful snapshot.
    a=m.read(auth);a['status']='not_authorized';auth.write_text(json.dumps(a))
    with self.assertRaises(ValueError):m.collect(matrix,digest,'999')
 def test_cell_claim_create_exclusive_preserves_first_attempt(self):
  with tempfile.TemporaryDirectory(dir=m.ROOT/'.tmp') as td:
   p=Path(td)/'claims/0.json';m.write(p,{'job':'first'})
   with self.assertRaises(FileExistsError):m.write(p,{'job':'second'})
   self.assertEqual(m.read(p),{'job':'first'})
if __name__=='__main__':unittest.main()
