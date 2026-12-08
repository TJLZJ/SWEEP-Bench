"""Independent v=.4 pilot/formal contracts and guarded attempts. No submission API."""
import argparse,hashlib,json,os,signal,subprocess,time
from pathlib import Path
from source_guard import ROOT,read_lock,require,sha,child_environment,check as check_sources
from protocol import identity
from recovery_monitor import run_guarded,Stalled,descendants,proc_table

CHECKPOINT='b0cd6733571218855cd26eb16ab05668db670a17cc9a6816d7159f0ae2507c88'
OLD_CONTRACT=Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343/contract.json')
CONDITIONS=[(m,e) for m in ('sync','async','rtc') for e in (3,10)]
def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x') as f:json.dump(value,f,sort_keys=True,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def read(path):return json.loads(Path(path).read_text())
def seal(path,value):
 path=Path(path)
 if path.exists():require(read(path)==value,'Conflicting immutable collection artifact');return
 temporary=path.with_name(path.name+f'.staging-{os.getpid()}-{time.time_ns()}')
 write(temporary,value)
 try:
  try:os.link(temporary,path)
  except FileExistsError:require(read(path)==value,'Conflicting immutable collection artifact')
 finally:temporary.unlink()


def validate(matrix,digest,stage=None):
 require(sha(matrix)==digest,'Matrix SHA changed');m=read(matrix)
 require(m['schema']==1 and m['stage'] in ('pilot','formal'),'Stage unknown')
 if stage is not None:require(m['stage']==stage,'Wrong stage')
 require(m['protocol']==identity() and m['checkpoint_id']==CHECKPOINT and m['training_step']==8000,'Protocol/checkpoint changed')
 require(m['checkpoint']==f'/shared/public/jianzhongchen/SWEEP-Bench/pi05/checkpoints/formal/{CHECKPOINT}','Foreign checkpoint path')
 require(m['output_root']==str(Path(read_lock()['output_root'])/m['stage']),'Foreign output root')
 expected=[(mode,e,10036,6,None) for mode,e in CONDITIONS] if m['stage']=='pilot' else [(mode,e,seed,50,216+j*6+i) for j,seed in enumerate((10000,20000,30000)) for i,(mode,e) in enumerate(CONDITIONS)]
 require(len(m['cells'])==len(expected),'Missing matrix cells')
 for cell,row in zip(m['cells'],expected):
  require((cell['mode'],cell['execute'],cell['seed'],cell['episodes'],cell['original_index'])==row,'Wrong cell identity/order')
  require(cell['speed']==.4 and cell['backgrounds']=='passing' and cell['checkpoint']==m['checkpoint'],'Changed scene/checkpoint')
 require(m['max_submissions_per_cell']==1 and m['automatic_retry'] is False,'Retry scope changed')
 require(m['total_episodes']==(36 if m['stage']=='pilot' else 900),'Scope count changed')
 require(m['resources']=={'gpus':1,'cpus':8,'memory':'64G','wall_time':'01:30:00' if m['stage']=='pilot' else '04:00:00','max_concurrency':4,'nodes':['node4','node5'],'no_requeue':True},'Resource budget changed')
 require(m['original_routes_inherited'] is False,'Old results cannot fill new matrix')
 return m

def prepare():
 check_sources('matrix_v2.py')
 lock=read_lock();old=read(OLD_CONTRACT)
 require(old['evaluation']['protocol']['protocol_id']==lock['original_protocol_id'],'Unexpected old protocol')
 for name,digest in old['evaluation']['protocol']['files'].items():require(sha(Path(lock['original_root'])/name)==digest,'Original checkout changed: '+name)
 require(sha(old['matrix'])==old['matrix_sha256'],'Old matrix changed')
 original=read(old['matrix']);require(original['checkpoint_id']==CHECKPOINT,'Original checkpoint changed')
 selected=[(i,c) for i,c in enumerate(original['cells']) if c['speed']==.4]
 require([i for i,c in selected]==list(range(216,234)),'Original v=.4 scope changed')
 checkpoint=old['checkpoint']
 from checkpoint_manifest import verify
 meta=verify(checkpoint,full=True)
 require(meta['checkpoint_id']==CHECKPOINT and meta['training_step']==8000,'Wrong training checkpoint')
 protocol=identity()
 outputs={}
 for stage in ('pilot','formal'):
  cells=[{**c,'original_index':i} for i,c in selected]
  if stage=='pilot':cells=[{**c,'seed':10036,'episodes':6,'original_index':None} for _,c in selected[:6]]
  contract={'schema':1,'stage':stage,'protocol':protocol,'checkpoint_id':CHECKPOINT,'training_step':8000,'checkpoint':checkpoint,'cells':cells,
   'total_episodes':36 if stage=='pilot' else 900,'output_root':str(Path(lock['output_root'])/stage),
   'max_submissions_per_cell':1,'automatic_retry':False,'original_routes_inherited':False,
   'resources':{'gpus':1,'cpus':8,'memory':'64G','wall_time':'01:30:00' if stage=='pilot' else '04:00:00','max_concurrency':4,'nodes':['node4','node5'],'no_requeue':True},
   'parent_contract':str(OLD_CONTRACT),'parent_contract_sha256':sha(OLD_CONTRACT),'parent_protocol_id':lock['original_protocol_id'],
   'resource_limits':{'gpu_peak_fraction':.8,'gpu_min_free_mib':4096,'rss_peak_bytes':54975581388},
   'pilot_not_formal':stage=='pilot','formal_requires_independent_pilot_pass':stage=='formal','gpu_submission_authorized':False}
  path=Path(lock['output_root'])/'contracts'/f'{stage}.json';write(path,contract);validate(path,sha(path));outputs[stage]={'path':str(path),'sha256':sha(path)}
 print(json.dumps({'protocol_id':protocol['protocol_id'],'contracts':outputs},indent=2))

def verify_authorization(m,digest,authorization,authorization_sha):
 require(authorization is not None and sha(authorization)==authorization_sha,'Explicit activation required')
 auth=read(authorization)
 require(auth['status']=='authorized' and auth['matrix_sha256']==digest and auth['stage']==m['stage'] and auth['protocol_id']==m['protocol']['protocol_id'],'Activation scope mismatch')
 require(sha(auth['preparation_review'])==auth['preparation_review_sha256'],'Preparation review changed')
 preparation=read(auth['preparation_review'])
 require(preparation['status']=='passed' and preparation['protocol_id']==m['protocol']['protocol_id'] and preparation['matrices_sha256'][m['stage']]==digest,'Preparation review scope mismatch')
 if m['stage']=='formal':
  require(sha(auth['pilot_review'])==auth['pilot_review_sha256'],'Independent pilot acceptance changed')
  acceptance=read(auth['pilot_review']);pilot=Path(read_lock()['output_root'])/'contracts/pilot.json'
  require(acceptance['status']=='passed' and acceptance['stage']=='pilot' and acceptance['protocol_id']==m['protocol']['protocol_id'] and acceptance['matrix_sha256']==sha(pilot) and acceptance['episodes']==36 and acceptance['cells']==6,'Independent complete pilot acceptance required')
  for name in ('routes','summary'):require(sha(Path(read_lock()['output_root'])/'pilot'/f'{name}.json')==acceptance[f'{name}_sha256'],'Pilot accepted artifact changed')
 return {'authorization':Path(authorization),'preparation_review':Path(auth['preparation_review']),**({'pilot_review':Path(auth['pilot_review']),'pilot_routes':Path(read_lock()['output_root'])/'pilot/routes.json','pilot_summary':Path(read_lock()['output_root'])/'pilot/summary.json'} if m['stage']=='formal' else {})}

def run(matrix,digest,authorization,authorization_sha):
 cancel={'signal':None};previous={}
 def mark(sig,frame):cancel['signal']=sig
 for sig in (signal.SIGTERM,signal.SIGINT):previous[sig]=signal.signal(sig,mark)
 try:return run_attempt(matrix,digest,authorization,authorization_sha,cancel)
 finally:
  for sig,handler in previous.items():signal.signal(sig,handler)
def not_cancelled(cancel):
 if cancel['signal'] is not None:raise InterruptedError('Cancelled before starting child')
def run_attempt(matrix,digest,authorization,authorization_sha,cancel):
 check_sources('matrix_v2.py')
 m=validate(matrix,digest)
 verify_authorization(m,digest,authorization,authorization_sha)
 require(os.environ.get('SLURM_ARRAY_JOB_ID','').isdigit() and os.environ.get('SLURM_ARRAY_TASK_ID','').isdigit(),'Only explicit Slurm array run supported')
 require(os.environ.get('CUDA_VISIBLE_DEVICES','') not in ('','-1') and ',' not in os.environ['CUDA_VISIBLE_DEVICES'],'One allocated GPU required')
 index=int(os.environ['SLURM_ARRAY_TASK_ID']);require(0<=index<len(m['cells']),'Index out of scope')
 job=os.environ['SLURM_ARRAY_JOB_ID'];tag=f'{job}_{index}';row=m['cells'][index]
 output=Path(m['output_root'])/'evaluations'/f'{tag}-{row["mode"]}-e{row["execute"]}-s{row["seed"]}-v{row["speed"]}'
 not_cancelled(cancel)
 write(Path(m['output_root'])/'claims'/f'{index}.json',{'matrix_sha256':digest,'authorization':str(Path(authorization).resolve()),'authorization_sha256':authorization_sha,'job':tag,'index':index,'max_submissions':1})
 audit=Path(m['output_root'])/'attempts'/tag;audit.mkdir(parents=True,exist_ok=False)
 env=child_environment();env.update(SWEEP_V2_STAGE=m['stage'],SWEEP_EVAL_PROTOCOL_ID=m['protocol']['protocol_id'],SWEEP_CHECKPOINT_ID=CHECKPOINT,SWEEP_RECOVERY_DIAGNOSTICS=str(audit/'diagnostics'))
 env['PYTHONPATH']+=os.pathsep+str(ROOT/'scripts/pi05/recovery_diagnostics')
 write(audit/'started.json',{'matrix_sha256':digest,'protocol_id':m['protocol']['protocol_id'],'index':index,'original_index':row['original_index'],'output':str(output),'job':tag,'time':time.time(),'source_root':str(ROOT)})
 sim=Path(read_lock()['sim_prefix'])/'bin/python'
 not_cancelled(cancel)
 uuid=subprocess.check_output([str(sim),'-c','import torch;print(str(torch.cuda.get_device_properties(0).uuid))'],text=True,env=env,timeout=60).strip()
 if not uuid.startswith('GPU-'):uuid='GPU-'+uuid
 write(audit/'gpu.json',{'uuid':uuid})
 samples=[]
 stream=(audit/'resources.jsonl').open('x',buffering=1)
 def sample(pid):
  used,total=map(int,subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=15).strip().split(','))
  rss=0
  for child in descendants(pid,proc_table()):
   try:rss+=int((Path('/proc')/str(child)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
   except (FileNotFoundError,ProcessLookupError):pass
  value={'time':time.time(),'gpu_used_mib':used,'gpu_total_mib':total,'rss':rss};samples.append(value);stream.write(json.dumps(value)+'\n')
 try:
  not_cancelled(cancel)
  code=run_guarded(['bash',str(ROOT/'scripts/pi05/evaluate_matrix.sbatch'),str(matrix),digest],output,audit/'diagnostics',cancel,env=env,cwd=ROOT,sample=sample)
  status='completed' if code==0 else 'command_failed'
 except Stalled as exc:code,status=75,'stalled';write(audit/'watchdog.json',{'error':str(exc)})
 except InterruptedError:code,status=130,'cancelled'
 except BaseException as exc:
  write(audit/'error.json',{'type':type(exc).__name__,'error':str(exc)});raise
 finally:stream.close()
 write(audit/'exit.json',{'returncode':code,'status':status,'time':time.time(),'automatic_retry':False,'samples':len(samples),'sampled_gpu_peak_mib':max((x['gpu_used_mib'] for x in samples),default=0),'sampled_rss_peak_bytes':max((x['rss'] for x in samples),default=0)})
 raise SystemExit(code)

def collect(matrix,digest,job):
 m=validate(matrix,digest);require(str(job).isdigit(),'Invalid job identity')
 accounting=subprocess.check_output(['sacct','--array','-X','-n','-P','-j',str(job),'-o','JobID%64,State%40,ExitCode'],text=True,timeout=60)
 rows=[line.split('|')[:3] for line in accounting.splitlines() if line.strip()]
 expected_jobs={f'{job}_{i}' for i in range(len(m['cells']))}
 require(len(rows)==len(expected_jobs) and {x[0] for x in rows}==expected_jobs and all(x[1]=='COMPLETED' and x[2]=='0:0' for x in rows),'Full successful terminal array required')
 paths=[];routes={};artifact_sha={str(Path(matrix).resolve()):digest};authorization_identity=None
 for i,cell in enumerate(m['cells']):
  tag=f'{job}_{i}';root=Path(m['output_root']);claim=read(root/'claims'/f'{i}.json')
  require(claim['job']==tag and claim['index']==i and claim['max_submissions']==1 and claim['matrix_sha256']==digest,'Attempt route differs from exclusive claim')
  binding=(claim['authorization'],claim['authorization_sha256'])
  if authorization_identity is None:authorization_identity=binding
  require(binding==authorization_identity,'Mixed activation across one array')
  proofs=verify_authorization(m,digest,*binding)
  artifact_sha[str(root/'claims'/f'{i}.json')]=sha(root/'claims'/f'{i}.json')
  for proof in proofs.values():artifact_sha[str(proof)]=sha(proof)

  audit=root/'attempts'/tag;start=read(audit/'started.json');exit=read(audit/'exit.json')
  require(start['matrix_sha256']==digest and start['index']==i and start['protocol_id']==m['protocol']['protocol_id'] and exit['returncode']==0,'Attempt did not pass')
  directory=root/'evaluations'/f'{tag}-{cell["mode"]}-e{cell["execute"]}-s{cell["seed"]}-v{cell["speed"]}'
  require(start['output']==str(directory) and directory.resolve().is_relative_to(root/'evaluations'),'Foreign result directory')
  path=directory/'episodes/results.json';result=read(path);config=result['config']
  require((config['inference_mode'],config['replan_steps'],config['seed'],config['requested_episodes'],config['speed'])==(cell['mode'],cell['execute'],cell['seed'],cell['episodes'],cell['speed']),'Result condition mismatch')
  require(config['policy_identity']['checkpoint_id']==CHECKPOINT and config['policy_identity']['training_step']==8000,'Wrong model result')
  resource=[json.loads(x) for x in (audit/'resources.jsonl').read_text().splitlines()]
  require(resource,'Missing resource evidence');limits=m['resource_limits']
  require(all(x['gpu_used_mib']/x['gpu_total_mib']<=limits['gpu_peak_fraction'] and x['gpu_total_mib']-x['gpu_used_mib']>=limits['gpu_min_free_mib'] and x['rss']<=limits['rss_peak_bytes'] for x in resource),'Resource contract exceeded')
  paths.append(path);routes[str(i)]={'job':tag,'original_index':cell['original_index'],'result':str(path),'result_sha256':sha(path),'matrix_sha256':digest,'protocol_id':m['protocol']['protocol_id']}
  for base in (directory,audit):
   for file in sorted(base.rglob('*')):
    if file.is_file():artifact_sha[str(file)]=sha(file)
 from summarize import aggregate
 summary=aggregate(paths,6 if m['stage']=='pilot' else 50,'readback_'+m['stage'])
 require(sum(c['n'] for c in summary['cells'])==m['total_episodes'],'Final sample count changed')
 for path,value in artifact_sha.items():require(sha(path)==value,'Artifact changed during collection')
 seal(Path(m['output_root'])/'routes.json',{'schema':1,'matrix_sha256':digest,'protocol_id':m['protocol']['protocol_id'],'cells':routes,'artifact_sha256':artifact_sha,'accounting':accounting})
 seal(Path(m['output_root'])/'summary.json',summary)
 print(json.dumps({'collected_cells':len(paths),'episodes':m['total_episodes'],'independent_review_pending':True}))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','collect']);p.add_argument('--matrix',type=Path);p.add_argument('--digest');p.add_argument('--authorization',type=Path);p.add_argument('--authorization-sha');p.add_argument('--job');a=p.parse_args()
 if a.action=='prepare':prepare()
 elif a.action=='collect':collect(a.matrix,a.digest,a.job)
 else:run(a.matrix,a.digest,a.authorization,a.authorization_sha)
