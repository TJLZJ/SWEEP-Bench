import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import launch as l

class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.ps=[]
  for key,value in [('BASE',self.root/'base'),('OUT',self.root/'base/launcher-v2'),('REPO',self.root/'repo')]:
   p=patch.object(l,key,value);p.start();self.addCleanup(p.stop)
  self.d=l.OUT/'pilot';self.d.mkdir(parents=True)
  for name in ['profile','review']:l.save(l.OUT/(name+'.json'),{})
  l.save(self.d/'authorization.json',{})
  self.m={'cells':[{}]*6,'resources':{'wall_time':'01:30:00'}}
  p=patch.object(l,'matrix',return_value=self.m);p.start();self.addCleanup(p.stop)
 def submit(self,stop=lambda:False,response=None):
  with patch.object(l,'gate',return_value={}),patch.object(l.subprocess,'run',return_value=response or subprocess.CompletedProcess([],0,'900\n','')) as run:
   result=l.submit('pilot',{},stop)
  return result,run
 def test_unknown_submit_no_second_call(self):
  with patch.object(l,'gate',return_value={}),patch.object(l.subprocess,'run',side_effect=subprocess.TimeoutExpired('sbatch',120)) as run:
   with self.assertRaises(subprocess.TimeoutExpired):l.submit('pilot',{},lambda:False)
   with self.assertRaisesRegex(ValueError,'never resubmit'):l.submit('pilot',{},lambda:False)
   self.assertEqual(run.call_count,1);self.assertTrue((self.d/'submission-unknown.json').exists())
 def test_socket_response_not_retried(self):
  with self.assertRaisesRegex(ValueError,'Uncertain'):self.submit(response=subprocess.CompletedProcess([],1,'','Batch job submission failed: Socket timed out'))
  with self.assertRaisesRegex(ValueError,'never resubmit'):self.submit()
 def test_paused_before_intent_no_submission(self):
  with self.assertRaisesRegex(ValueError,'before intent'):self.submit(lambda:True)
  self.assertFalse((self.d/'intent.json').exists())
 def test_paused_after_intent_no_submission(self):
  answers=iter([False,True])
  with patch.object(l,'gate',return_value={}),patch.object(l.subprocess,'run') as run:
   with self.assertRaisesRegex(ValueError,'after intent'):l.submit('pilot',{},lambda:next(answers))
   run.assert_not_called();self.assertTrue((self.d/'intent.json').exists());self.assertFalse((self.d/'receipt.json').exists())
 def test_receipt_roundtrip_and_mutation_rejected(self):
  r,run=self.submit();self.assertEqual(l.receipt('pilot'),r);run.assert_called_once()
  (self.d/'authorization.json').write_text('{}\n')
  with self.assertRaisesRegex(ValueError,'binding'):l.receipt('pilot')
 def test_partial_receipt_never_published(self):
  target=self.d/'x.json'
  with patch.object(l.os,'link',side_effect=OSError('crash')):
   with self.assertRaises(OSError):l.save(target,{'a':1})
  self.assertFalse(target.exists());l.save(target,{'a':1})
  with self.assertRaises(FileExistsError):l.save(target,{'a':2})
  self.assertEqual(l.read(target),{'a':1})
 def test_scope_queue_allows_external(self):
  with patch.object(l,'query',return_value='212276|212276|RUNNING\n212308|212308|RUNNING\n'):
   self.assertFalse(l.owned_queue(['900'])['scope_active'])
  with patch.object(l,'query',return_value='900|900_3|RUNNING\n'):
   self.assertTrue(l.owned_queue(['900'])['scope_active'])
 def test_accounting_exact_expansion(self):
  with patch.object(l,'query',return_value='900_0|COMPLETED|0:0\n900_1|FAILED|75:0\n'):
   self.assertEqual(len(l.accounting({'900':[0,1]})['rows']),2)
  for raw in ['900_[0-1]|COMPLETED|0:0\n','900_0|COMPLETED|0:0\n','900_0|RUNNING|0:0\n900_1|FAILED|75:0\n']:
   with patch.object(l,'query',return_value=raw),self.assertRaises((ValueError,l.IncompleteAccounting)):l.accounting({'900':[0,1]})
 def test_lock_real_cross_process(self):
  locks=[self.root/f'lock{i}' for i in range(4)]
  for p in locks:p.touch()
  code='import fcntl,sys;f=open(sys.argv[1]);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)'
  with patch.object(l,'LOCKS',locks),l.locks():
   for p in locks+[l.OUT/'scope.lock']:
    self.assertNotEqual(subprocess.run(['python3','-c',code,str(p)],capture_output=True).returncode,0)
  self.assertEqual(subprocess.run(['python3','-c',code,str(locks[0])],capture_output=True).returncode,0)
 def record(self,tasks='0-5'):
  return f'JobId=900 JobState=RUNNING ArrayJobId=900 ArrayTaskId={tasks} ArrayTaskThrottle=4 UserId=jianzhongchen(2020) Partition=gpu ExcNodeList=node[2-3] NumCPUs=8 CPUs/Task=8 NumNodes=1 MinMemoryNode=64G TimeLimit=01:30:00 Requeue=0 Restarts=0 WorkDir={l.REPO} Comment=readback-v2-{l.sha(l.OUT/"profile.json")} TresPerNode=gres/gpu:1 NodeList=node5'
 def test_resource_exact_contract(self):
  r={'job_id':'900','indices':list(range(6))};self.assertEqual(len(l.resources(self.record(),r,'pilot')),1)
  for old,new in [('NumCPUs=8','NumCPUs=9'),('Restarts=0','Restarts=1'),('ArrayTaskThrottle=4','ArrayTaskThrottle=8'),('node5','node2'),('gres/gpu:1','gres/gpu:2'),('0-5','0-4'),('0-5','0,...')]:
   with self.assertRaises(ValueError):l.resources(self.record().replace(old,new),r,'pilot')
 def test_worker_identity_rejects_before_claim(self):
  r={'job_id':'900','indices':list(range(6))};env={'SLURM_ARRAY_JOB_ID':'900','SLURM_ARRAY_TASK_ID':'2','SLURMD_NODENAME':'node4','SLURM_RESTART_COUNT':'0'}
  self.assertEqual(l.worker_identity('pilot',r,env),2)
  for k,v in [('SLURM_ARRAY_JOB_ID','901'),('SLURM_ARRAY_TASK_ID','6'),('SLURM_RESTART_COUNT','1'),('SLURMD_NODENAME','node3')]:
   with self.assertRaises(ValueError):l.worker_identity('pilot',r,{**env,k:v})
 def test_worker_exec_unchanged_core_after_receipt(self):
  r,_=self.submit();env={'SLURM_ARRAY_JOB_ID':'900','SLURM_ARRAY_TASK_ID':'2','SLURMD_NODENAME':'node5'}
  with patch.object(l,'auth'),patch.dict(os.environ,env),patch.object(l,'query',return_value=self.record('2')),patch.object(l,'core_command',return_value=['/python','matrix_v2.py','run']),patch.object(l.os,'execve') as execute:
   l.worker('pilot');execute.assert_called_once();self.assertTrue((self.d/'workers/900_2.json').exists())
  self.assertFalse((l.BASE/'pilot/claims/2.json').exists())
 def test_follow_pause_does_not_submit_or_cancel(self):
  r,_=self.submit()
  with patch.object(l.subprocess,'run') as run:l.follow('pilot',r,lambda:True);run.assert_not_called()
  self.assertEqual(l.read(self.d/'state.json')['status'],'paused');self.assertTrue((self.d/'receipt.json').exists())
 def test_failed_terminal_never_collect_or_retry(self):
  r,_=self.submit();a={'rows':{f'900_{i}':{'state':'FAILED' if i==2 else 'COMPLETED','exit':'75:0' if i==2 else '0:0'} for i in range(6)}}
  with patch.object(l,'accounting',return_value=a),patch.object(l,'owned_queue',return_value={'scope_active':[]}),patch.object(l,'resource_snapshot',return_value={}),patch.object(l.subprocess,'run') as run:
   l.follow('pilot',r,lambda:False);run.assert_not_called()
  self.assertEqual(l.read(self.d/'state.json')['status'],'needs_attention')
 def test_query_fault_keeps_receipt_then_pauses(self):
  r,_=self.submit();cancel={'yes':False}
  def fault(*args):cancel['yes']=True;raise subprocess.TimeoutExpired('sacct',60)
  with patch.object(l,'accounting',side_effect=fault),patch.object(l.subprocess,'run') as run:l.follow('pilot',r,lambda:cancel['yes']);run.assert_not_called()
  self.assertEqual(l.read(self.d/'state.json')['status'],'paused');self.assertEqual(l.receipt('pilot'),r)
 def setup_auth(self,stage):
  d=l.OUT/stage;d.mkdir(exist_ok=True)
  (l.OUT/'review.json').unlink();l.save(l.OUT/'review.json',{'status':'passed','source_sha256':l.sha(l.__file__),'profile_sha256':l.sha(l.OUT/'profile.json')})
  a={'status':'authorized','root_authorized':True,'startup_replacement_authorized':True,'stage':stage,'protocol_id':l.PID,'matrix_sha256':l.MATRICES[stage],'launcher_profile_sha256':l.sha(l.OUT/'profile.json'),'launcher_review_sha256':l.sha(l.OUT/'review.json'),'preparation_review':str(l.BASE/'preparation/review.json'),'preparation_review_sha256':l.PREP}
  if (d/'authorization.json').exists():(d/'authorization.json').unlink()
  l.save(d/'authorization.json',a);return a
 def test_formal_rejects_missing_pilot(self):
  self.setup_auth('formal')
  with patch.object(l,'validate_profile',return_value={}),self.assertRaises(KeyError):l.auth('formal')
 def test_pilot_activation_does_not_authorize_formal(self):
  self.setup_auth('pilot')
  with patch.object(l,'validate_profile',return_value={}):l.auth('pilot')
  with patch.object(l,'validate_profile',return_value={}),self.assertRaises(FileNotFoundError):l.auth('formal')
 def test_no_retry_flag_resource_command(self):
  argv=l.command('pilot');self.assertIn('--no-requeue',argv);self.assertIn('--array=0-5%4',argv);self.assertIn('--exclude=node2,node3',argv);self.assertIn('--time=01:30:00',argv)


 def test_pending_empty_node_actual_slurm_representation(self):
  r={'job_id':'900','indices':list(range(6))}
  raw=self.record().replace('JobState=RUNNING','JobState=PENDING').replace('NodeList=node5','NodeList=')
  self.assertEqual(len(l.resources(raw,r,'pilot')),1)
  with self.assertRaises(ValueError):l.resources(raw.replace('JobState=PENDING','JobState=RUNNING'),r,'pilot')
 def proof(self,r,i):
  p=self.d/'workers'/f'900_{i}.json'
  l.save(p,{'receipt_sha256':l.sha(self.d/'receipt.json'),'authorization_sha256':r['authorization_sha256'],'matrix_sha256':l.MATRICES['pilot'],'job_id':'900','index':i,'restarts':0,'resource_readback':self.record(str(i)),'source_sha256':l.sha(l.__file__)})
  return p
 def test_terminal_scontrol_eviction_uses_worker_proofs(self):
  r,_=self.submit()
  for i in range(6):self.proof(r,i)
  a={'rows':{f'900_{i}':{'state':'COMPLETED','exit':'0:0'} for i in range(6)}}
  with patch.object(l,'query',side_effect=subprocess.CalledProcessError(1,'scontrol')):v=l.resource_snapshot('pilot',r,a)
  self.assertEqual(len(v['worker_proofs_sha256']),6);self.assertFalse(v['rows'])
  p=self.d/'workers/900_2.json';d=l.read(p);d['source_sha256']='bad';p.write_text(json.dumps(d))
  with self.assertRaisesRegex(ValueError,'source/activation'):l.worker_proof('pilot',r,2)
 def test_full_collection_resumes_idempotently_and_binds_proofs(self):
  r,_=self.submit()
  for i in range(6):
   self.proof(r,i);l.save(l.BASE/'pilot/claims'/f'{i}.json',{'job':f'900_{i}','authorization_sha256':r['authorization_sha256']})
  l.save(l.BASE/'pilot/routes.json',{});l.save(l.BASE/'pilot/summary.json',{})
  a={'rows':{f'900_{i}':{'state':'COMPLETED','exit':'0:0'} for i in range(6)}}
  with patch.object(l,'accounting',return_value=a),patch.object(l,'owned_queue',return_value={'scope_active':[]}),patch.object(l,'resource_snapshot',return_value={}),patch.object(l,'core_command',return_value=['collect']),patch.object(l.subprocess,'run') as run:
   l.follow('pilot',r,lambda:False);first=l.sha(self.d/'complete.json');l.follow('pilot',r,lambda:False)
   self.assertEqual(l.sha(self.d/'complete.json'),first);self.assertEqual(run.call_count,2)
  self.assertEqual(len(l.read(self.d/'complete.json')['worker_proofs_sha256']),6)
  terminal=l.read(self.d/'terminal.json');terminal['receipt_sha256']='wrong';(self.d/'terminal.json').write_text(json.dumps(terminal))
  with patch.object(l,'accounting',return_value=a),patch.object(l,'owned_queue',return_value={'scope_active':[]}),self.assertRaisesRegex(ValueError,'terminal evidence'):l.follow('pilot',r,lambda:False)
 def test_formal_complete_pilot_and_receipt_binding(self):
  a=self.setup_auth('formal');review=self.root/'pilot-review.json'
  for name in ('routes','summary'):l.save(l.BASE/'pilot'/f'{name}.json',{})
  # The launcher receipt validator is separately tested; this fixture isolates the stage gate.
  l.save(self.d/'receipt.json',{'job_id':'900'})
  l.save(self.d/'complete.json',{'status':'complete_pending_independent_review','receipt_sha256':l.sha(self.d/'receipt.json')})
  value={'status':'passed','stage':'pilot','protocol_id':l.PID,'matrix_sha256':l.MATRICES['pilot'],'episodes':36,'cells':6,'routes_sha256':l.sha(l.BASE/'pilot/routes.json'),'summary_sha256':l.sha(l.BASE/'pilot/summary.json'),'launcher_receipt_sha256':l.sha(self.d/'receipt.json')}
  for changed,ok in [({},True),({'episodes':35},False),({'launcher_receipt_sha256':'bad'},False)]:
   review.write_text(json.dumps({**value,**changed}));a.update(pilot_review=str(review),pilot_review_sha256=l.sha(review));(l.OUT/'formal/authorization.json').write_text(json.dumps(a))
   with patch.object(l,'validate_profile',return_value={}),patch.object(l,'receipt',return_value={'job_id':'900'}):
    if ok:l.auth('formal')
    else:
     with self.assertRaises(ValueError):l.auth('formal')


 def test_actual_six_scontrol_records_colon_keys(self):
  raw=(Path(__file__).parent/'scontrol-212583.txt').read_text()
  lines=[x for x in raw.splitlines() if x.strip()];self.assertEqual(len(lines),6)
  expected={'Partition':'gpu','AllocNode:Sid':'dev:3317468','CPUs/Task':'8','ReqB:S:C:T':'0:0:*:*','Socks/Node':'*','NtasksPerN:B:S:C':'0:0:*:*','NumCPUs':'8','MinMemoryNode':'64G','TimeLimit':'01:30:00','Requeue':'0','Restarts':'0','TresPerNode':'gres/gpu:1','ArrayTaskThrottle':'4'}
  for line in lines:
   fields=l.fields(line)
   for key,value in expected.items():self.assertEqual(fields[key],value,(key,line))
  # Exercise every real field through resources with only the test profile/path mapping.
  raw=raw.replace('/shared/home/jianzhongchen/Projects/SWEEP-Bench-cpu-readback-v2',str(l.REPO)).replace('readback-v2-48335f977760e8913a55242e70ef0d084e667c4d2f3436be11eca19412fd37d8','readback-v2-'+l.sha(l.OUT/'profile.json'))
  self.assertEqual(len(l.resources(raw,{'job_id':'212583','indices':list(range(6))},'pilot')),6)
 def test_actual_colon_parser_rejects_real_resource_drift(self):
  raw=(Path(__file__).parent/'scontrol-212583.txt').read_text().replace('/shared/home/jianzhongchen/Projects/SWEEP-Bench-cpu-readback-v2',str(l.REPO)).replace('readback-v2-48335f977760e8913a55242e70ef0d084e667c4d2f3436be11eca19412fd37d8','readback-v2-'+l.sha(l.OUT/'profile.json'))
  for before,after in [('Partition=gpu ','Partition=other '),('CPUs/Task=8 ','CPUs/Task=4 '),('Restarts=0 ','Restarts=1 ')]:
   with self.assertRaises(ValueError):l.resources(raw.replace(before,after),{'job_id':'212583','indices':list(range(6))},'pilot')
 def test_minimal_parser_repro(self):
  values=l.fields('Partition=gpu AllocNode:Sid=dev:3317468 CPUs/Task=8 ReqB:S:C:T=0:0:*:*')
  self.assertEqual(values,{'Partition':'gpu','AllocNode:Sid':'dev:3317468','CPUs/Task':'8','ReqB:S:C:T':'0:0:*:*'})


 def test_zero_start_guard_requires_absent_claims_and_exact_failure(self):
  previous=self.root/'previous';review=self.root/'zero-review.json'
  l.save(previous/'pilot/receipt.json',{'job_id':'212583','indices':list(range(6)),'source_sha256':'34f52edb7bfc0b5bad04a7690cf7073cf3df45d3e7373bcbf4944a41b0b11882'})
  l.save(review,{'status':'zero_start_verified','job_id':'212583','core_claims':0,'effective_evaluations':0,'files_sha256':{}})
  realsha=l.sha
  def digest(p):return '34f52edb7bfc0b5bad04a7690cf7073cf3df45d3e7373bcbf4944a41b0b11882' if str(p).endswith('.tmp/launcher-v1/launch.py') else realsha(p)
  a={'rows':{f'212583_{i}':{'state':'FAILED','exit':'1:0'} for i in range(6)}}
  with patch.object(l,'PREVIOUS',previous),patch.object(l,'ZERO_REVIEW',review),patch.object(l,'sha',side_effect=digest),patch.object(l,'accounting',return_value=a),patch.object(l,'owned_queue',return_value={'scope_active':[]}):
   l.zero_start_gate();(l.BASE/'pilot/claims').mkdir(parents=True)
   with self.assertRaisesRegex(ValueError,'Prior core/worker'):l.zero_start_gate()
   (l.BASE/'pilot/claims').rmdir();a['rows']['212583_0']={'state':'COMPLETED','exit':'0:0'}
   with self.assertRaisesRegex(ValueError,'exactly FAILED1'):l.zero_start_gate()
 def test_replacement_requires_explicit_root_flag(self):
  a=self.setup_auth('pilot');a['startup_replacement_authorized']=False;(self.d/'authorization.json').write_text(json.dumps(a))
  with patch.object(l,'validate_profile',return_value={}),self.assertRaisesRegex(ValueError,'replacement activation'):l.auth('pilot')

if __name__=='__main__':unittest.main()
