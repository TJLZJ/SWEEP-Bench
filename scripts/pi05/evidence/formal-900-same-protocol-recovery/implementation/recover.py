"""One explicit infrastructure-only supplement to the frozen e57 formal matrix.

No numerical source, original claim, result or launcher journal is edited.
Preparation/profile sealing requires all 18 original tasks terminal and offqueue.
"""
import argparse
from contextlib import ExitStack,contextmanager
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

REPO=Path('/shared/home/jianzhongchen/Projects/SWEEP-Bench-cpu-readback-v2')
BASE=Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/cpu-readback-v2')
OUT=BASE/'formal-recovery-v1'
LAUNCHER=REPO/'.tmp/launcher-v2/launch.py'
LAUNCHER_SHA='6e1c20d4012ff8184a6bf321e6bb46c89b1b210d6237c9d09e5f70f7de005d9e'
ORIGINAL_JOB='213952'
PROTOCOL='e57c7c687ae7aecf154f638d6cc76bc034036f27bb1f19153b0a91358bf0734e'
MATRIX_SHA='3421e91459a5f01c3752fd3c11dbd6abce33e5bda4a757c018b84314d3f0c45a'
CHECKPOINT='b0cd6733571218855cd26eb16ab05668db670a17cc9a6816d7159f0ae2507c88'
BUDGET={'original_contract_max_submissions_per_cell':1,'additional_submissions_per_approved_failed_cell':1,'max_total_formal_submissions_per_cell':2,'automatic_retry':False,'complete_cells_rerun':False,'partial_episodes_combined':False}

def helpers():
 import hashlib
 assert hashlib.sha256(LAUNCHER.read_bytes()).hexdigest()==LAUNCHER_SHA,'Frozen launcher helper drift'
 spec=importlib.util.spec_from_file_location('frozen_launcher_helpers',LAUNCHER);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def need(ok,message):
 if not ok:raise ValueError(message)
def read(p):return json.loads(Path(p).read_text())
def core():
 sys.path.insert(0,str(REPO/'scripts/pi05'))
 import matrix_v2
 return matrix_v2

def matrix(h):
 m=h.matrix('formal');need(m['protocol']['protocol_id']==PROTOCOL and m['checkpoint_id']==CHECKPOINT and m['training_step']==8000,'Frozen identity changed')
 need(h.sha(BASE/'contracts/formal.json')==MATRIX_SHA and len(m['cells'])==18 and m['total_episodes']==900,'Original matrix changed');return m

def result_dir(m,job,i):
 c=m['cells'][i]
 return BASE/'formal/evaluations'/f'{job}_{i}-{c["mode"]}-e{c["execute"]}-s{c["seed"]}-v{c["speed"]}'

def files_sha(h,paths):
 found={}
 for path in paths:
  p=Path(path)
  if p.is_dir():
   for f in sorted(p.rglob('*')):
    if f.is_file():found[str(f)]=h.sha(f)
  else:found[str(p)]=h.sha(p)
 return found

def verify_files(h,files):
 for p,digest in files.items():need(h.sha(p)==digest,'Artifact drift: '+p)

def select_scope(account):
 need(set(account['rows'])=={f'{ORIGINAL_JOB}_{i}' for i in range(18)},'Incomplete original array')
 complete=[];failed=[]
 for i in range(18):
  x=account['rows'][f'{ORIGINAL_JOB}_{i}']
  if x=={'state':'COMPLETED','exit':'0:0'}:complete.append(i)
  else:
   need(x['state'] in {'FAILED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','CANCELLED'},'Nonterminal/unknown original state')
   failed.append(i)
 need(failed,'No incomplete cells require recovery');return complete,failed

@contextmanager
def locks(h):
 OUT.mkdir(parents=True,exist_ok=True)
 with ExitStack() as stack:
  for p in [*h.LOCKS,h.OUT/'scope.lock',OUT/'observer.lock']:
   f=stack.enter_context(p.open('a+' if p.parent==OUT else 'r'));h.fcntl.flock(f,h.fcntl.LOCK_EX|h.fcntl.LOCK_NB)
  yield

def original_gate(h):
 account=h.accounting({ORIGINAL_JOB:list(range(18))});q=h.owned_queue([ORIGINAL_JOB]);need(not q['scope_active'],'Original formal array still active')
 r=h.receipt('formal');need(r['job_id']==ORIGINAL_JOB and r['indices']==list(range(18)),'Wrong original receipt')
 need(read(h.OUT/'formal/state.json')['status']=='needs_attention','Original observer has not stopped after failure')
 return account,q,r

def failure(h,m,i,account):
 report=BASE/'incidents'/f'{ORIGINAL_JOB}_{i}'/'independent-review.json';d=read(report)
 need(d['status']=='independently_classified_infrastructure_failure' and d['job']==f'{ORIGINAL_JOB}_{i}' and d['cell_index']==i and d['original_index']==m['cells'][i]['original_index'],'Missing exact independent infrastructure classification')
 need(d['protocol_id']==PROTOCOL and d['matrix_sha256']==MATRIX_SHA and d['exit_code']==account['rows'][d['job']]['exit'],'Failure identity mismatch')
 # A different infrastructure signature needs a separately reviewed implementation change.
 need(d['classification']=='native_camera_cpu_readback_stall' and d['exit_code']=='75:0','Unreviewed infrastructure signature')
 need(account['rows'][d['job']]=={'state':'FAILED','exit':'75:0'},'Wrong exact failure terminal state')
 verify_files(h,d['files_sha256'])
 directory=result_dir(m,ORIGINAL_JOB,i);audit=BASE/'formal/attempts'/f'{ORIGINAL_JOB}_{i}'
 need(not (directory/'episodes/results.json').exists(),'A complete result cannot be retried')
 f=read(directory/'episodes/failure.json');exit=read(audit/'exit.json')
 need(f['complete'] is False and f['requested_episodes']==50 and 0<=f['completed_episodes']<50 and f['completed_episodes']==d['excluded_completed_partial_episodes'],'Partial evidence count mismatch')
 need(exit['status']=='stalled' and exit['returncode']==75,'Failure is not the independently classified stall')
 claim=BASE/'formal/claims'/f'{i}.json';need(read(claim)['job']==f'{ORIGINAL_JOB}_{i}','Original claim mismatch')
 proofs=files_sha(h,[directory,audit,claim,report]);proofs.update(d['files_sha256'])
 return {'index':i,'job':d['job'],'classification':d['classification'],'excluded_partial_episodes':f['completed_episodes'],'independent_review':str(report),'independent_review_sha256':h.sha(report),'files_sha256':proofs}

def full_result_identity(value,m,i,job):
 c=value['config'];cell=m['cells'][i];episodes=value['episodes']
 need(len(episodes)==50 and c['requested_episodes']==50,'Only complete 50-episode cells are accepted; never concatenate partials')
 need((c['inference_mode'],c['replan_steps'],c['seed'],c['speed'])==(cell['mode'],cell['execute'],cell['seed'],cell['speed']),'Wrong condition')
 need([ep['episode_seed'] for ep in episodes]==list(range(cell['seed'],cell['seed']+50)),'Wrong episode seed range')
 need(c['protocol']==m['protocol'] and c['policy_identity']['protocol_id']==PROTOCOL and c['policy_identity']['checkpoint_id']==CHECKPOINT and c['policy_identity']['training_step']==8000,'Wrong protocol/model')
 need(c['policy_identity']['run_id']==f'{job}_{i}' and c['policy_identity']['checkpoint']==m['checkpoint'],'Policy run/checkpoint path mismatch')
 need(c['source_identity']['checkout']==str(REPO) and c['policy_identity']['source_identity']['checkout']==str(REPO),'Mixed checkout')
 need(c['control_frequency']==20 and c['delay_steps']==2 and c['action_horizon']==10 and c['timing_protocol']=='controlled_steps_v1','Changed numerical protocol')
 return c

def validate_cell(h,m,job,i,supplement=False):
 directory=result_dir(m,job,i);result=directory/'episodes/results.json';value=read(result);c=full_result_identity(value,m,i,job)
 need(read(directory/'server-ready.json')==read(directory/'policy-info.json')==c['policy_identity'],'Server readiness/info/result policy identity mismatch')
 audit=(OUT if supplement else BASE/'formal')/'attempts'/f'{job}_{i}'
 claim=(OUT if supplement else BASE/'formal')/'claims'/f'{i}.json';cl=read(claim)
 start=read(audit/'started.json');exit=read(audit/'exit.json')
 need(cl['job']==f'{job}_{i}' and cl['index']==i and cl['matrix_sha256']==MATRIX_SHA and cl['max_submissions']==1,'Claim identity changed')
 need(start['output']==str(directory) and start['index']==i and start['matrix_sha256']==MATRIX_SHA and start['protocol_id']==PROTOCOL and exit['returncode']==0,'Attempt identity/status changed')
 if supplement:
  r=receipt(h);worker_resources(h,start['resource_readback'],r,i);need(start['receipt_sha256']==h.sha(OUT/'receipt.json'),'Started receipt mismatch');need(job==r['job_id'] and i in r['indices'] and cl['receipt_sha256']==h.sha(OUT/'receipt.json') and cl['authorization_sha256']==r['authorization_sha256'],'Supplement result not bound to receipt')
 else:
  r=h.receipt('formal');h.worker_proof('formal',r,i);need(job==ORIGINAL_JOB and cl['authorization_sha256']==r['authorization_sha256'],'Original route not bound to receipt')
 resources=[json.loads(x) for x in (audit/'resources.jsonl').read_text().splitlines()];limits=m['resource_limits']
 need(resources and all(x['gpu_used_mib']/x['gpu_total_mib']<=limits['gpu_peak_fraction'] and x['gpu_total_mib']-x['gpu_used_mib']>=limits['gpu_min_free_mib'] and x['rss']<=limits['rss_peak_bytes'] for x in resources),'Resource contract exceeded')
 # Reuse the frozen per-cell parser/pairing checks. Full six-condition and video
 # gates are applied by the original strict aggregate at final publication.
 from summarize import aggregate
 aggregate([result],50)
 from transport_v2 import validate_receipt,SCHEMA
 need(c['observation_transport']==SCHEMA,'Wrong transport')
 for n,ep in enumerate(value['episodes']):validate_receipt(result.parent/'workers'/f'episode_{n:04d}',ep['length'])
 hashes=files_sha(h,[directory,audit,claim])
 if not supplement:hashes.update(files_sha(h,[h.OUT/'formal/workers'/f'{job}_{i}.json']))
 return {'index':i,'job':f'{job}_{i}','original_index':m['cells'][i]['original_index'],'result':str(result),'result_sha256':h.sha(result),'episodes':50,'protocol_id':PROTOCOL,'matrix_sha256':MATRIX_SHA,'artifact_sha256':hashes,'source':'supplement' if supplement else 'original'}

def prepare(h):
 with locks(h):
  account,queue,r=original_gate(h);complete,failed=select_scope(account);m=matrix(h);source=h.core_sources();core()
  # Nothing is sealed until the original array is terminal and every failure classified.
  failures={str(i):failure(h,m,i,account) for i in failed}
  routes={str(i):validate_cell(h,m,ORIGINAL_JOB,i) for i in complete}
  parent=[h.OUT/'formal'/n for n in ('authorization.json','intent.json','receipt.json','response.json','state.json','terminal.json')]
  protected=files_sha(h,[*parent,BASE/'contracts/formal.json',h.OUT/'profile.json',h.OUT/'review.json',LAUNCHER])
  for i in range(18):protected.update(files_sha(h,[BASE/'formal/claims'/f'{i}.json']))
  profile={'schema':1,'source_sha256':h.sha(__file__),'helper_sha256':LAUNCHER_SHA,'protocol_id':PROTOCOL,'matrix_sha256':MATRIX_SHA,'checkpoint_id':CHECKPOINT,'training_step':8000,'original_job':ORIGINAL_JOB,'targets':failed,'budget':BUDGET,'core_files_sha256':source,'protected_files_sha256':protected,'original_terminal':account,'original_queue':queue,'preserved_routes':routes,'failures':failures}
  h.save(OUT/'profile.json',profile)

def profile(h,full=False):
 p=read(OUT/'profile.json');need(p['source_sha256']==h.sha(__file__) and p['helper_sha256']==LAUNCHER_SHA and p['budget']==BUDGET,'Recovery code/budget changed')
 need(p['protocol_id']==PROTOCOL and p['matrix_sha256']==MATRIX_SHA and p['checkpoint_id']==CHECKPOINT and p['original_job']==ORIGINAL_JOB,'Recovery identity changed')
 complete,failed=select_scope(p['original_terminal']);need(p['targets']==failed and set(p['preserved_routes'])==set(map(str,complete)) and set(p['failures'])==set(map(str,failed)),'Recovery scope drift')
 verify_files(h,p['protected_files_sha256']);need(h.core_sources()==p['core_files_sha256'],'Source/SDK drift')
 if full:
  for route in p['preserved_routes'].values():verify_files(h,route['artifact_sha256'])
  for f in p['failures'].values():verify_files(h,f['files_sha256'])
 return p

def activation(h):
 p=profile(h);a=read(OUT/'authorization.json');review=read(OUT/'review.json')
 need(review['status']=='passed' and review['profile_sha256']==h.sha(OUT/'profile.json') and review['source_sha256']==h.sha(__file__),'Independent supplemental review missing')
 need(a['status']=='authorized' and a['root_authorized'] is True and a['profile_sha256']==h.sha(OUT/'profile.json') and a['review_sha256']==h.sha(OUT/'review.json') and a['indices']==p['targets'] and a['max_total_formal_submissions_per_cell']==2,'Explicit one-time budget authorization required')
 return p

def command(h,p):
 python=read(REPO/'scripts/pi05/runtime_lock.json')['sim_prefix']+'/bin/python'
 argv=[python,str(Path(__file__).resolve()),'worker']
 return ['sbatch','--parsable','--partition=gpu','--exclude=node2,node3','--array='+','.join(map(str,p['targets']))+'%4','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time=04:00:00','--no-requeue','--chdir='+str(REPO),'--job-name=sweep-formal-recovery-v1','--comment=formal-recovery-'+h.sha(OUT/'profile.json'),'--output='+str(OUT/'slurm-%A_%a.log'),'--wrap=exec '+shlex.join(argv)]

def submit(h,p,stopped):
 need(not (OUT/'intent.json').exists() and not (OUT/'receipt.json').exists(),'Existing intent/receipt: no second supplemental submission')
 account,queue,_=original_gate(h);need(account['rows']==p['original_terminal']['rows'],'Original terminal status changed')
 profile(h,True);need(not stopped(),'Paused before intent')
 argv=command(h,p);h.save(OUT/'intent.json',{'argv':argv,'indices':p['targets'],'profile_sha256':h.sha(OUT/'profile.json'),'review_sha256':h.sha(OUT/'review.json'),'authorization_sha256':h.sha(OUT/'authorization.json'),'source_sha256':h.sha(__file__),'gate':{'accounting':account,'queue':queue},'time':time.time()})
 need(not stopped(),'Paused after intent; manual reconciliation, never resubmit')
 try:r=subprocess.run(argv,text=True,capture_output=True,timeout=120)
 except BaseException as exc:h.save(OUT/'submission-unknown.json',{'error':str(exc),'no_retry':True});raise
 h.save(OUT/'response.json',{'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr});need(r.returncode==0 and r.stdout.strip().isdecimal(),'Unknown receipt; never resubmit')
 receipt={'job_id':r.stdout.strip(),'indices':p['targets'],'profile_sha256':h.sha(OUT/'profile.json'),'intent_sha256':h.sha(OUT/'intent.json'),'response_sha256':h.sha(OUT/'response.json'),'authorization_sha256':h.sha(OUT/'authorization.json'),'source_sha256':h.sha(__file__),'formal_attempt':2}
 h.save(OUT/'receipt.json',receipt);return receipt

def receipt(h):
 r=read(OUT/'receipt.json');p=read(OUT/'profile.json');i=read(OUT/'intent.json');response=read(OUT/'response.json')
 need(str(r['job_id']).isdigit() and r['indices']==p['targets'] and r['formal_attempt']==2,'Receipt scope changed')
 for key,name in [('profile_sha256','profile.json'),('intent_sha256','intent.json'),('response_sha256','response.json'),('authorization_sha256','authorization.json')]:need(r[key]==h.sha(OUT/name),'Receipt binding changed')
 need(r['source_sha256']==h.sha(__file__) and i['argv']==command(h,p) and i['indices']==p['targets'] and i['authorization_sha256']==r['authorization_sha256'] and i['review_sha256']==h.sha(OUT/'review.json'),'Intent code/authorization changed')
 need(response['returncode']==0 and response['stdout'].strip()==r['job_id'],'Receipt does not match actual response');return r

def worker_resources(h,raw,r,i):
 rows=[h.fields(x) for x in raw.splitlines() if x.strip()];need(len(rows)==1,'Ambiguous worker resource record');v=rows[0]
 fixed={'ArrayJobId':r['job_id'],'ArrayTaskThrottle':'4','Partition':'gpu','ExcNodeList':'node[2-3]','NumCPUs':'8','CPUs/Task':'8','NumNodes':'1','MinMemoryNode':'64G','TimeLimit':'04:00:00','Requeue':'0','Restarts':'0','WorkDir':str(REPO),'Comment':'formal-recovery-'+h.sha(OUT/'profile.json'),'UserId':'jianzhongchen(2020)','TresPerNode':'gres/gpu:1'}
 for k,value in fixed.items():need(v.get(k)==value,'Wrong worker resource: '+k)
 need(h.indices(v['ArrayTaskId'])=={i} and v['NodeList'] in ('node4','node5'),'Wrong worker index/node');return v

def worker(h):
 deadline=time.monotonic()+180
 while not (OUT/'receipt.json').exists() and time.monotonic()<deadline:time.sleep(.2)
 p=activation(h);r=receipt(h);m=matrix(h);c=core()
 need(os.environ.get('SLURM_ARRAY_JOB_ID')==r['job_id'] and os.environ.get('SLURM_ARRAY_TASK_ID','').isdigit() and os.environ.get('SLURM_RESTART_COUNT','0')=='0','Wrong worker Slurm identity/restart')
 i=int(os.environ['SLURM_ARRAY_TASK_ID']);need(i in p['targets'],'Cell not in approved failure set')
 need(os.environ.get('SLURMD_NODENAME') in ('node4','node5') and os.environ.get('CUDA_VISIBLE_DEVICES','') not in ('','-1') and ',' not in os.environ['CUDA_VISIBLE_DEVICES'],'One allocated GPU on an approved node required')
 raw=h.query(['scontrol','show','job','-o',f'{r["job_id"]}_{i}']);worker_resources(h,raw,r,i)
 claim={'job':f'{r["job_id"]}_{i}','index':i,'max_submissions':1,'matrix_sha256':MATRIX_SHA,'receipt_sha256':h.sha(OUT/'receipt.json'),'authorization_sha256':r['authorization_sha256'],'original_claim':str(BASE/'formal/claims'/f'{i}.json'),'original_claim_sha256':h.sha(BASE/'formal/claims'/f'{i}.json')}
 cancel={'signal':None}
 def mark(sig,frame):cancel['signal']=sig
 for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,mark)
 c.not_cancelled(cancel);h.save(OUT/'claims'/f'{i}.json',claim)
 audit=OUT/'attempts'/claim['job'];audit.mkdir(parents=True,exist_ok=False);output=result_dir(m,r['job_id'],i)
 need(not output.exists(),'Output already exists; never overwrite')
 h.save(audit/'started.json',{'job':claim['job'],'index':i,'matrix_sha256':MATRIX_SHA,'protocol_id':PROTOCOL,'output':str(output),'source_root':str(REPO),'receipt_sha256':h.sha(OUT/'receipt.json'),'resource_readback':raw,'time':time.time()})
 env=c.child_environment();env.update(SWEEP_V2_STAGE='formal',SWEEP_EVAL_PROTOCOL_ID=PROTOCOL,SWEEP_CHECKPOINT_ID=CHECKPOINT,SWEEP_RECOVERY_DIAGNOSTICS=str(audit/'diagnostics'));env['PYTHONPATH']+=os.pathsep+str(REPO/'scripts/pi05/recovery_diagnostics')
 sim=read(REPO/'scripts/pi05/runtime_lock.json')['sim_prefix']+'/bin/python';c.not_cancelled(cancel)
 uuid=subprocess.check_output([sim,'-c','import torch;print(str(torch.cuda.get_device_properties(0).uuid))'],text=True,env=env,timeout=60).strip()
 if not uuid.startswith('GPU-'):uuid='GPU-'+uuid
 h.save(audit/'gpu.json',{'uuid':uuid});samples=[]
 with (audit/'resources.jsonl').open('x',buffering=1) as stream:
  def sample(pid):
   used,total=map(int,subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=15).strip().split(','));rss=0
   for child in c.descendants(pid,c.proc_table()):
    try:rss+=int((Path('/proc')/str(child)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
    except (FileNotFoundError,ProcessLookupError):pass
   value={'time':time.time(),'gpu_used_mib':used,'gpu_total_mib':total,'rss':rss};samples.append(value);stream.write(json.dumps(value)+'\n')
  try:
   c.not_cancelled(cancel);code=c.run_guarded(['bash',str(REPO/'scripts/pi05/evaluate_matrix.sbatch'),str(BASE/'contracts/formal.json'),MATRIX_SHA],output,audit/'diagnostics',cancel,env=env,cwd=REPO,sample=sample);status='completed' if code==0 else 'command_failed'
  except c.Stalled as exc:code,status=75,'stalled';h.save(audit/'watchdog.json',{'error':str(exc)})
  except InterruptedError:code,status=130,'cancelled'
  except BaseException as exc:h.save(audit/'error.json',{'type':type(exc).__name__,'error':str(exc)});raise
 h.save(audit/'exit.json',{'returncode':code,'status':status,'time':time.time(),'automatic_retry':False,'samples':len(samples),'sampled_gpu_peak_mib':max((x['gpu_used_mib'] for x in samples),default=0),'sampled_rss_peak_bytes':max((x['rss'] for x in samples),default=0)})
 raise SystemExit(code)

def merged_routes(p,new,r,complete=True):
 need(set(new).issubset(set(map(str,p['targets']))),'Supplement cannot replace a preserved complete cell')
 routes=dict(p['preserved_routes'])
 for key,value in new.items():
  need(value['index']==int(key) and value['job']==f'{r["job_id"]}_{key}' and value['episodes']==50 and value['protocol_id']==PROTOCOL and value['matrix_sha256']==MATRIX_SHA,'Wrong supplemental route')
  routes[key]=value
 if complete:need(set(routes)==set(map(str,range(18))),'Full 18 cells required')
 need(len({str(Path(x['result']).resolve()) for x in routes.values()})==len(routes),'Duplicate result paths')
 return routes

def publish(h,path,value):
 if path.exists():need(read(path)==value,'Sealed publication conflict')
 else:h.save(path,value)

def finalize(h,p,r,new,terminal):
 routes=merged_routes(p,new,r);m=matrix(h)
 for value in routes.values():verify_files(h,value['artifact_sha256'])
 from summarize import aggregate
 summary=aggregate([Path(routes[str(i)]['result']) for i in range(18)],50,'readback_formal')
 need(summary['protocol_id']==PROTOCOL and summary['checkpoint_id']==CHECKPOINT and sum(x['n'] for x in summary['cells'])==900 and len(summary['combined_seed_batches'])==6,'Incomplete strict formal aggregate')
 need(all(x['n']==150 for x in summary['combined_seed_batches']) and len(summary['initial_image_comparisons'])==150,'Incomplete six-condition groups')
 for value in routes.values():verify_files(h,value['artifact_sha256'])
 budget={'original_job':ORIGINAL_JOB,'replacement_job':r['job_id'],'targets':p['targets'],'rule':BUDGET,'submission_count_by_index':{str(i):2 if i in p['targets'] else 1 for i in range(18)},'excluded_partial_episodes':sum(x['excluded_partial_episodes'] for x in p['failures'].values()),'failure_evidence':p['failures'],'original_accounting':p['original_terminal'],'replacement_accounting':terminal,'receipt_sha256':h.sha(OUT/'receipt.json')}
 for name,value in [('routes.json',{'protocol_id':PROTOCOL,'cells':routes,'original_preserved_unchanged':True}),('summary.json',summary),('budget.json',budget)]:publish(h,OUT/'final'/name,value)
 done={'status':'complete_pending_independent_review','cells':18,'episodes':900,'protocol_id':PROTOCOL,'profile_sha256':h.sha(OUT/'profile.json'),'receipt_sha256':h.sha(OUT/'receipt.json'),'files_sha256':{str(OUT/'final'/n):h.sha(OUT/'final'/n) for n in ('routes.json','summary.json','budget.json')}}
 publish(h,OUT/'complete.json',done)

def write_state(h,value):
 # State is the only mutable supplemental file. It never changes original journals.
 p=OUT/'state.json';tmp=OUT/f'.state-{os.getpid()}.json'
 with tmp.open('w') as f:json.dump(value,f,sort_keys=True,indent=2);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p);h.fsync_dir(OUT)

def follow(h,p,r,stopped):
 delay=30
 while not stopped():
  try:receipt(h);a=h.accounting({r['job_id']:r['indices']},False);q=h.owned_queue([r['job_id']]);delay=30
  except (subprocess.CalledProcessError,subprocess.TimeoutExpired,h.IncompleteAccounting):
   write_state(h,{'status':'waiting_accounting','receipt_sha256':h.sha(OUT/'receipt.json')});end=time.monotonic()+delay
   while not stopped() and time.monotonic()<end:time.sleep(.5)
   delay=min(delay*2,120);continue
  write_state(h,{'status':'following','receipt_sha256':h.sha(OUT/'receipt.json'),'accounting':a,'queue':q})
  if all(x['state'] in h.TERMINAL for x in a['rows'].values()) and not q['scope_active']:
   core();m=matrix(h);new={};failed=[]
   for i in r['indices']:
    if a['rows'][f'{r["job_id"]}_{i}']=={'state':'COMPLETED','exit':'0:0'}:new[str(i)]=validate_cell(h,m,r['job_id'],i,True)
    else:failed.append(i)
   publish(h,OUT/'terminal.json',{'accounting':a,'receipt_sha256':h.sha(OUT/'receipt.json')})
   if failed:
    routes=merged_routes(p,new,r,False);publish(h,OUT/'partial.json',{'status':'incomplete_no_retry','missing':failed,'cells':routes,'episodes':len(routes)*50});write_state(h,{'status':'needs_attention','failed_indices':failed,'no_third_submission':True});return
   if stopped():break
   finalize(h,p,r,new,a);write_state(h,read(OUT/'complete.json'));return
  end=time.monotonic()+30
  while not stopped() and time.monotonic()<end:time.sleep(.5)
 write_state(h,{'status':'paused','submitted_jobs_preserved':True,'receipt_sha256':h.sha(OUT/'receipt.json')})

def dispatch(h,mode):
 cancel={'yes':False}
 def stop(*args):cancel['yes']=True
 for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
 with locks(h):
  try:
   p=activation(h);r=submit(h,p,lambda:cancel['yes']) if mode=='launch' else receipt(h)
   follow(h,p,r,lambda:cancel['yes'])
  except BaseException as exc:write_state(h,{'status':'paused' if cancel['yes'] else 'needs_attention','error':str(exc),'submitted_jobs_preserved':True,'no_automatic_resubmit':True});raise

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','follow','worker']);args=parser.parse_args();h=helpers()
 if args.action=='prepare':prepare(h)
 elif args.action=='worker':worker(h)
 else:dispatch(h,args.action)
