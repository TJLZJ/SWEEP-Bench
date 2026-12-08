from contextlib import nullcontext
from pathlib import Path
import json
import os
import signal
import sys
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch
import recover as r

class RecoveryTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  helper=Path(__file__).parents[1]/'sweep-readback-v2-launcher-v2/launch.py'
  if not helper.exists():helper=r.LAUNCHER
  with patch.object(r,'LAUNCHER',helper):self.h=r.helpers()
  for module,key,value in [(r,'OUT',self.root/'supplement'),(r,'BASE',self.root/'base'),(r,'REPO',self.root/'repo'),(self.h,'OUT',self.root/'original-launcher')]:
   p=patch.object(module,key,value);p.start();self.addCleanup(p.stop)
  r.OUT.mkdir();self.h.save(r.OUT/'profile.json',{'targets':[3]});self.h.save(r.OUT/'review.json',{});self.h.save(r.OUT/'authorization.json',{})
  self.p={'targets':[3],'original_terminal':self.account(),'preserved_routes':{str(i):self.route(i,'213952') for i in range(18) if i!=3}}
 def account(self):return {'rows':{f'213952_{i}':{'state':'FAILED' if i==3 else 'COMPLETED','exit':'75:0' if i==3 else '0:0'} for i in range(18)}}
 def route(self,i,job,episodes=50):return {'index':i,'job':f'{job}_{i}','result':str(self.root/f'{job}_{i}/results.json'),'episodes':episodes,'protocol_id':r.PROTOCOL,'matrix_sha256':r.MATRIX_SHA,'artifact_sha256':{}}
 def test_scope_exact_terminal_partition(self):
  complete,failed=r.select_scope(self.account());self.assertEqual(failed,[3]);self.assertEqual(len(complete),17)
  a=self.account();a['rows']['213952_4']['state']='RUNNING'
  with self.assertRaises(ValueError):r.select_scope(a)
  a=self.account();del a['rows']['213952_4']
  with self.assertRaises(ValueError):r.select_scope(a)
 def test_prepare_does_not_seal_before_terminal(self):
  (r.OUT/'profile.json').unlink()
  with patch.object(r,'locks',return_value=nullcontext()),patch.object(r,'original_gate',side_effect=ValueError('Original array running')),patch.object(r,'matrix') as matrix:
   with self.assertRaises(ValueError):r.prepare(self.h)
   matrix.assert_not_called();self.assertFalse((r.OUT/'profile.json').exists())
 def test_partial_never_merges_or_overwrites_complete(self):
  receipt={'job_id':'900','indices':[3]};old=json.dumps(self.p['preserved_routes'],sort_keys=True)
  good={'3':self.route(3,'900')};routes=r.merged_routes(self.p,good,receipt);self.assertEqual(len(routes),18);self.assertEqual(json.dumps(self.p['preserved_routes'],sort_keys=True),old)
  for new in [{'3':self.route(3,'900',36)},{'2':self.route(2,'900')},{'3':self.route(3,'901')},{}]:
   with self.assertRaises(ValueError):r.merged_routes(self.p,new,receipt)
 def test_unique_resolved_paths(self):
  p={**self.p,'preserved_routes':dict(self.p['preserved_routes'])};p['preserved_routes']['1']={**p['preserved_routes']['1'],'result':p['preserved_routes']['0']['result']}
  with self.assertRaisesRegex(ValueError,'Duplicate'):r.merged_routes(p,{'3':self.route(3,'900')},{'job_id':'900'})
 def full_result(self,n=50):
  cell={'mode':'async','execute':10,'seed':10000,'speed':.4,'original_index':219};matrix={'cells':[cell]*18,'protocol':{'protocol_id':r.PROTOCOL},'checkpoint':'/frozen-checkpoint'}
  c={'inference_mode':'async','replan_steps':10,'seed':10000,'speed':.4,'requested_episodes':50,'protocol':matrix['protocol'],'policy_identity':{'protocol_id':r.PROTOCOL,'checkpoint_id':r.CHECKPOINT,'training_step':8000,'run_id':'213952_3','checkpoint':'/frozen-checkpoint','source_identity':{'checkout':str(r.REPO)}},'source_identity':{'checkout':str(r.REPO)},'control_frequency':20,'delay_steps':2,'action_horizon':10,'timing_protocol':'controlled_steps_v1'}
  return {'config':c,'episodes':[{'episode_seed':10000+i,'success':False,'length':1} for i in range(n)]},matrix
 def test_zero_success_complete_is_preserved_not_retried(self):
  value,m=self.full_result();r.full_result_identity(value,m,3,'213952')
  value,m=self.full_result(36)
  with self.assertRaisesRegex(ValueError,'complete 50'):r.full_result_identity(value,m,3,'213952')
  value,m=self.full_result();value['episodes'][-1]['episode_seed']=10000
  with self.assertRaisesRegex(ValueError,'seed range'):r.full_result_identity(value,m,3,'213952')
 def submit(self,stop=lambda:False,response=None):
  with patch.object(r,'original_gate',return_value=(self.account(),{'scope_active':[]},{})),patch.object(r,'profile',return_value=self.p),patch.object(r,'command',return_value=['sbatch','frozen']),patch.object(r.subprocess,'run',return_value=response or subprocess.CompletedProcess([],0,'900\n','')) as run:
   value=r.submit(self.h,self.p,stop)
  return value,run
 def test_unknown_submission_cannot_be_repeated(self):
  with patch.object(r,'original_gate',return_value=(self.account(),{},{})),patch.object(r,'profile',return_value=self.p),patch.object(r,'command',return_value=['sbatch']),patch.object(r.subprocess,'run',side_effect=subprocess.TimeoutExpired('sbatch',120)) as run:
   with self.assertRaises(subprocess.TimeoutExpired):r.submit(self.h,self.p,lambda:False)
   with self.assertRaisesRegex(ValueError,'no second'):r.submit(self.h,self.p,lambda:False)
   self.assertEqual(run.call_count,1)
 def test_cancel_before_and_after_intent(self):
  with self.assertRaisesRegex(ValueError,'before intent'):self.submit(lambda:True)
  self.assertFalse((r.OUT/'intent.json').exists());answers=iter([False,True])
  with patch.object(r,'original_gate',return_value=(self.account(),{},{})),patch.object(r,'profile',return_value=self.p),patch.object(r,'command',return_value=['sbatch']),patch.object(r.subprocess,'run') as run:
   with self.assertRaisesRegex(ValueError,'after intent'):r.submit(self.h,self.p,lambda:next(answers))
   run.assert_not_called();self.assertTrue((r.OUT/'intent.json').exists())
 def test_receipt_bound_and_second_launch_rejected(self):
  value,_=self.submit()
  with patch.object(r,'command',return_value=['sbatch','frozen']):self.assertEqual(r.receipt(self.h),value)
  with self.assertRaisesRegex(ValueError,'no second'):self.submit()
  (r.OUT/'authorization.json').write_text('{}\n')
  with patch.object(r,'command',return_value=['sbatch','frozen']),self.assertRaisesRegex(ValueError,'binding'):r.receipt(self.h)
 def real_record(self,i=3):
  raw=(Path(__file__).parent/'scontrol-213952.txt').read_text();lines=[x for x in raw.splitlines() if x.strip()]
  original=next(x for x in lines if self.h.fields(x).get('JobState')=='RUNNING')
  values=self.h.fields(original)
  # Only relocation/route/comment change; preserve actual Slurm key layout/values.
  original=original.replace('ArrayJobId=213952','ArrayJobId=900').replace('ArrayTaskId='+values['ArrayTaskId']+' ','ArrayTaskId='+str(i)+' ').replace('WorkDir='+values['WorkDir'],'WorkDir='+str(r.REPO)).replace('Comment='+values['Comment'],'Comment=formal-recovery-'+self.h.sha(r.OUT/'profile.json'))
  return original
 def test_real_full_scontrol_resource_contract(self):
  raw=self.real_record();receipt={'job_id':'900','indices':[3]};r.worker_resources(self.h,raw,receipt,3)
  for old,new in [('Partition=gpu ','Partition=wrong '),('CPUs/Task=8 ','CPUs/Task=4 '),('Restarts=0 ','Restarts=1 '),('ArrayTaskId=3 ','ArrayTaskId=4 ')]:
   with self.assertRaises(ValueError):r.worker_resources(self.h,raw.replace(old,new),receipt,3)
 def test_publication_interrupted_then_resumable(self):
  path=r.OUT/'final/routes.json';r.publish(self.h,path,{'a':1});digest=self.h.sha(path);r.publish(self.h,path,{'a':1});self.assertEqual(self.h.sha(path),digest)
  with self.assertRaises(ValueError):r.publish(self.h,path,{'a':2})
 def test_observer_pause_keeps_receipt_and_never_cancels(self):
  receipt,_=self.submit()
  with patch.object(r.subprocess,'run') as run:r.follow(self.h,self.p,receipt,lambda:True);run.assert_not_called()
  self.assertEqual(r.read(r.OUT/'state.json')['status'],'paused');self.assertTrue((r.OUT/'receipt.json').exists())
 def test_query_failure_waits_and_preserves_submission(self):
  receipt,_=self.submit();cancel={'yes':False}
  def fault(*args):cancel['yes']=True;raise subprocess.TimeoutExpired('sacct',60)
  with patch.object(r,'receipt',return_value=receipt),patch.object(self.h,'accounting',side_effect=fault),patch.object(r.subprocess,'run') as run:r.follow(self.h,self.p,receipt,lambda:cancel['yes']);run.assert_not_called()
  self.assertTrue((r.OUT/'receipt.json').exists())
 def test_locks_include_original_dispatcher_and_all_old_guards(self):
  old=[self.root/f'guard{i}' for i in range(4)]
  for p in old:p.touch()
  self.h.OUT.mkdir();(self.h.OUT/'scope.lock').touch()
  code='import fcntl,sys;f=open(sys.argv[1]);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)'
  with patch.object(self.h,'LOCKS',old),r.locks(self.h):
   for p in [*old,self.h.OUT/'scope.lock',r.OUT/'observer.lock']:self.assertNotEqual(subprocess.run(['python3','-c',code,str(p)],capture_output=True).returncode,0)


 def test_worker_claim_is_separate_and_executes_frozen_pipeline(self):
  receipt,_=self.submit();old=r.BASE/'formal/claims/3.json';self.h.save(old,{'job':'213952_3','max_submissions':1});oldsha=self.h.sha(old)
  self.h.save(r.REPO/'scripts/pi05/runtime_lock.json',{'sim_prefix':'/sim'})
  value,m=self.full_result();c=types.SimpleNamespace(child_environment=lambda:{'PYTHONPATH':'frozen'},not_cancelled=lambda cancel:None,run_guarded=lambda *a,**kw:0,Stalled=type('Stalled',(Exception,),{}))
  calls=[]
  def guarded(argv,output,diag,cancel,**kw):calls.append((argv,str(output),kw['env']));return 0
  c.run_guarded=guarded
  env={'SLURM_ARRAY_JOB_ID':'900','SLURM_ARRAY_TASK_ID':'3','SLURM_RESTART_COUNT':'0','SLURMD_NODENAME':'node4','CUDA_VISIBLE_DEVICES':'0'}
  original_handlers={sig:signal.getsignal(sig) for sig in (signal.SIGTERM,signal.SIGINT)}
  try:
   with patch.object(r,'activation',return_value=self.p),patch.object(r,'receipt',return_value=receipt),patch.object(r,'matrix',return_value=m),patch.object(r,'core',return_value=c),patch.object(self.h,'query',return_value=self.real_record()),patch.object(r.subprocess,'check_output',return_value='GPU-test\n'),patch.dict(os.environ,env):
    with self.assertRaises(SystemExit) as exited:r.worker(self.h)
    self.assertEqual(exited.exception.code,0)
  finally:
   for sig,handler in original_handlers.items():signal.signal(sig,handler)
  self.assertEqual(self.h.sha(old),oldsha);claim=r.read(r.OUT/'claims/3.json');self.assertEqual(claim['job'],'900_3');self.assertEqual(claim['max_submissions'],1)
  self.assertEqual(calls[0][0],['bash',str(r.REPO/'scripts/pi05/evaluate_matrix.sbatch'),str(r.BASE/'contracts/formal.json'),r.MATRIX_SHA]);self.assertIn('900_3-',calls[0][1]);self.assertEqual(calls[0][2]['SWEEP_V2_STAGE'],'formal')
  # Exclusive supplement claim blocks a second worker before server/physics launch.
  with self.assertRaises(FileExistsError):self.h.save(r.OUT/'claims/3.json',claim)


 def test_actual_validate_cell_rejects_run_receipt_claim_mismatches(self):
  receipt,_=self.submit();value,m=self.full_result();value['config']['policy_identity']['run_id']='900_3';value['config']['observation_transport']='transport';m['resource_limits']={'gpu_peak_fraction':.8,'gpu_min_free_mib':4096,'rss_peak_bytes':1000000}
  directory=r.result_dir(m,'900',3);audit=r.OUT/'attempts/900_3'
  self.h.save(directory/'episodes/results.json',value)
  for name in ('server-ready.json','policy-info.json'):self.h.save(directory/name,value['config']['policy_identity'])
  claim={'job':'900_3','index':3,'matrix_sha256':r.MATRIX_SHA,'max_submissions':1,'receipt_sha256':self.h.sha(r.OUT/'receipt.json'),'authorization_sha256':receipt['authorization_sha256']}
  self.h.save(r.OUT/'claims/3.json',claim)
  self.h.save(audit/'started.json',{'output':str(directory),'index':3,'matrix_sha256':r.MATRIX_SHA,'protocol_id':r.PROTOCOL,'receipt_sha256':self.h.sha(r.OUT/'receipt.json'),'resource_readback':self.real_record()})
  self.h.save(audit/'exit.json',{'returncode':0});(audit/'resources.jsonl').write_text(json.dumps({'gpu_used_mib':1000,'gpu_total_mib':48000,'rss':1000})+'\n')
  summary=types.SimpleNamespace(aggregate=lambda *args:None);transport=types.SimpleNamespace(SCHEMA='transport',validate_receipt=lambda *args:None)
  with patch.dict(sys.modules,{'summarize':summary,'transport_v2':transport}),patch.object(r,'receipt',return_value=receipt):
   route=r.validate_cell(self.h,m,'900',3,True);self.assertEqual(route['episodes'],50)
   for key,bad in [('job','901_3'),('receipt_sha256','bad'),('authorization_sha256','bad')]:
    (r.OUT/'claims/3.json').write_text(json.dumps({**claim,key:bad}))
    with self.assertRaises(ValueError):r.validate_cell(self.h,m,'900',3,True)
   (r.OUT/'claims/3.json').write_text(json.dumps(claim))
   original=value['config']['policy_identity']['run_id'];value['config']['policy_identity']['run_id']='213952_3';(directory/'episodes/results.json').write_text(json.dumps(value))
   with self.assertRaisesRegex(ValueError,'Policy run'):r.validate_cell(self.h,m,'900',3,True)
   value['config']['policy_identity']['run_id']=original;(directory/'episodes/results.json').write_text(json.dumps(value));(directory/'policy-info.json').write_text('{}')
   with self.assertRaisesRegex(ValueError,'Server readiness'):r.validate_cell(self.h,m,'900',3,True)
 def test_real_finalize_crash_after_routes_then_restart(self):
  receipt,_=self.submit();new={'3':self.route(3,'900')};p={**self.p,'failures':{'3':{'excluded_partial_episodes':36}}}
  originals={}
  for route in [*p['preserved_routes'].values(),new['3']]:
   path=Path(route['result']);self.h.save(path,{'route':route['job']});route['artifact_sha256']={str(path):self.h.sha(path)};originals[str(path)]=path.read_bytes()
  summary={'protocol_id':r.PROTOCOL,'checkpoint_id':r.CHECKPOINT,'cells':[{'n':50} for i in range(18)],'combined_seed_batches':[{'n':150} for i in range(6)],'initial_image_comparisons':[{} for i in range(150)]}
  aggregate_calls=[]
  def aggregate(paths,count,stage):aggregate_calls.append((paths,count,stage));return summary
  module=types.SimpleNamespace(aggregate=aggregate);save=self.h.save
  def fail_once(path,value):
   if str(path).endswith('final/summary.json'):raise OSError('injected crash after routes publication')
   return save(path,value)
  with patch.dict(sys.modules,{'summarize':module}),patch.object(r,'matrix',return_value={}):
   with patch.object(self.h,'save',side_effect=fail_once),self.assertRaises(OSError):r.finalize(self.h,p,receipt,new,{'rows':{}})
   self.assertTrue((r.OUT/'final/routes.json').exists());self.assertFalse((r.OUT/'complete.json').exists());routes_sha=self.h.sha(r.OUT/'final/routes.json')
   r.finalize(self.h,p,receipt,new,{'rows':{}})
  self.assertEqual(self.h.sha(r.OUT/'final/routes.json'),routes_sha);self.assertEqual(r.read(r.OUT/'complete.json')['episodes'],900)
  self.assertTrue(all(count==50 and stage=='readback_formal' and len(paths)==18 for paths,count,stage in aggregate_calls))
  for name,data in originals.items():self.assertEqual(Path(name).read_bytes(),data)

if __name__=='__main__':unittest.main()
