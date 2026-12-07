"""Independent CPU-only runtime verification; writes only a new review.json."""
import hashlib, json, os, re, subprocess, time
from pathlib import Path
import numpy as np
from PIL import Image
import replay_residency as ab
import replay_prefix38 as replay
import residency_slot as slot
import recover_formal as formal

R=Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343/recovery-v1')
S=R/'diagnostic-residency-ab'; D=S/'204434'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def command(args):return subprocess.check_output(args,text=True,timeout=30)
identity=read(D/'identity.json'); uuid=identity['gpu_uuid']
assert identity['diagnostic_only'] and identity['node']=='node5'
sources={'replay_residency.py':identity['source_sha256'],'replay_prefix38.py':identity['replay_sha256'],'diagnose_render.py':identity['hook_sha256']}
for name,digest in sources.items():assert sha(Path('scripts/pi05')/name)==digest
assert sha(R/'plan.json')==identity['plan_sha256']
_,contract=formal.validate_plan(R/'plan.json')
prefix_path=R/'diagnostic-seed30022/trace-prefix38.json'
assert sha(prefix_path)==identity['prefix_sha256']==replay.PREFIX_SHA
prefix=read(prefix_path); expected=replay.reconstruct(prefix)
reference_dir=Path(prefix['source_trace']).parent
reference=read(reference_dir/'initial-states.jsonl')
summary=read(D/'evidence-summary.json')
for name,digest in summary['files_sha256'].items():assert sha(D/name)==digest,(name,'summary digest mismatch')
arms={};phase_sets={};samples={}
for arm in 'AB':
 out=D/arm; ep=out/'episodes/workers/episode_0000'
 assert ab.verify_result(out,prefix_path,uuid)=={'steps':38,'exact_actions':True,'initial_gate':True}
 initial=read(ep/'initial-states.jsonl')
 images={key:np.array(Image.open(ep/'initial-images'/f'30022-{key}.png')) for key in ('fixed_cam','wrist_cam')}
 replay.initial_gate(initial['state'],reference,images,reference_dir,prefix['initial_state_sha256'])
 assert initial['initial_state_sha256']==prefix['initial_state_sha256']
 result=read(ep/'results.json');assert result['diagnostic_only'] and result['model_loaded'] is False
 session=read(out/'session.json');assert session['arm']==arm and session['server_resident']==(arm=='B') and session['worker_loads_model'] is False
 exit=read(out/'exit.json');assert exit['returncode']==0 and exit['status']=='complete'
 phases=lines(out/'state-phases.jsonl'); phase_sets[arm]=phases
 assert all(not p.get('nonfinite') for p in phases)
 assert all(a['monotonic_ns']<=b['monotonic_ns'] for a,b in zip(phases,phases[1:]))
 assert [p['step'] for p in phases if p['phase']=='native_step_exit']==list(range(1,39))
 assert any(p['step']==38 and p['phase']=='native_render_exit' for p in phases)
 samples[arm]=resource=lines(out/'process-resources.jsonl')
 assert all(x['gpu']['uuid']==uuid for x in resource)
 mem=[int(re.search(r'^MemAvailable:\s+(\d+) kB$',x['host_meminfo']['value'],re.M)[1])/1024**2 for x in resource]
 arms[arm]={'steps':38,'exact_initial_state_and_rgb':True,'exact_actions':True,'phase_records':len(phases),
  'nonfinite_records':0,'resource_samples':len(resource),'gpu_total_peak_mib':max(int(x['gpu']['fb_memory_usage']['used'].split()[0]) for x in resource),
  'host_mem_available_min_gib':min(mem),'start_monotonic_ns':session['monotonic_ns'],'exit_monotonic_ns':exit['monotonic_ns']}
assert arms['A']['exit_monotonic_ns']<arms['B']['start_monotonic_ns']
for rel in ['trace.jsonl','initial-states.jsonl']:
 assert sha(D/'A/episodes/workers/episode_0000'/rel)==sha(D/'B/episodes/workers/episode_0000'/rel)
assert not (D/'A/server-intent.json').exists()
before=read(D/'B/server-before.json');after=read(D/'B/server-after.json')
os.environ['SLURM_JOB_ID']='204434'
for row in (before,after):
 ab.idle_gate(row['info'],row['stats'],contract)
 resident=row['residency'];proc=resident['process']
 assert resident['gpu_uuid']==uuid and proc['pid']==str(row['info']['pid']) and 'C' in proc['type']
 assert proc['used_memory']=='8606 MiB' and resident['pid_identity']['state']!='Z'
assert before['info']==after['info']
assert before['residency']['pid_identity']['start']==after['residency']['pid_identity']['start']
assert before['monotonic_ns']<phase_sets['B'][0]['monotonic_ns']<phase_sets['B'][-1]['monotonic_ns']<after['monotonic_ns']
pid=str(before['info']['pid']); start=before['residency']['pid_identity']['start']
replay_samples=[x for x in samples['B'] if phase_sets['B'][0]['monotonic_ns']<=x['monotonic_ns']<=phase_sets['B'][-1]['monotonic_ns']]
assert replay_samples
for x in replay_samples:
 assert x['processes'][pid]['start']==start
 assert any(p['pid']==pid and 'C' in p['type'] and int(p['used_memory'].split()[0])>0 for p in x['gpu']['processes'])
assert all(not any(p.get('type')=='C' for p in x['gpu']['processes']) for x in samples['A'])
capacity=read(S/'capacity.json');intent=read(S/'submission-intent.json');receipt=read(S/'submission-receipt.json')
assert capacity['status']=='restored' and capacity['outcome']=='diagnostic_terminal'
assert receipt['job_id']==capacity['diagnostic_job_id']=='204434'
assert receipt['command']==intent['command'] and intent['placement']==receipt['placement']==capacity['placement']==slot.PLACEMENT
assert '--partition=gpu' in receipt['command'] and '--exclude=node2,node3,node4' in receipt['command']
assert slot.active_count(intent['allocation_rows'])<=3
assert capacity['diagnostic_source_sha256']==receipt['diagnostic_source_sha256']==identity['source_sha256']
assert capacity['source_sha256']==receipt['source_sha256']==sha(Path('scripts/pi05/residency_slot.py'))
def parse_throttle(raw,target):
 rows=[dict(re.findall(r'(\S+?)=(\S*)',line)) for line in raw.strip().splitlines()]
 assert rows and all(r['ArrayJobId']=='194482' and r['UserId'].endswith(f'({os.getuid()})') and r['ArrayTaskThrottle']==str(target) for r in rows)
 return len(rows)
records={}
for target in (3,4):
 operation=read(S/f'throttle-{target}-operation.json');readback=read(S/f'throttle-{target}-readback.json')
 assert operation['command']==['scontrol','update','JobId=194482',f'ArrayTaskThrottle={target}']
 records[str(target)]=parse_throttle(readback['raw'],target)
 assert readback['raw']==capacity['throttle_after' if target==3 else 'after']
assert capacity['finished_at']>read(D/'comparison.json')['time']
account=command(['sacct','-X','-n','-P','-j','204434','-o','JobID,State,ExitCode,Elapsed,NodeList,Comment'])
assert any(x.split('|')[:3]==['204434','COMPLETED','0:0'] for x in account.splitlines())
all_queue=command(['squeue','-h','--array','-u',str(os.getuid()),'-o','%i|%T|%N'])
queue='\n'.join(x for x in all_queue.splitlines() if x.split('|')[0]=='204434');assert not queue.strip()
live_throttle=slot.throttle('194482',4)
state_bytes=(R/'state.json').read_bytes();state=json.loads(state_bytes)
assert all('diagnostic-' not in row['result'] and row['job_id']!='204434' for row in state['routes'].values())
files={str(p.relative_to(D)):sha(p) for p in sorted(D.rglob('*')) if p.is_file() and p.name!='review.json'}
slot_files={p.name:sha(p) for p in sorted(S.iterdir()) if p.is_file() and p.suffix=='.json'}
review={'schema':1,'status':'passed','scope':'Independent CPU-only verification of diagnostic 204434 runtime evidence, not formal evaluation acceptance or a bug fix',
 'reviewer':'libero_final_verify','time':time.time(),'job_id':'204434','identity':identity,'arms':arms,
 'residency':{'pid':int(pid),'process_starttime':start,'gpu_uuid':uuid,'before_after_memory_mib':8606,'in_replay_resident_samples':len(replay_samples),'predictions_resets_errors':0},
 'capacity':{'status':'restored','formal_array':'194482','submission_formal_active':slot.active_count(intent['allocation_rows']),'historical_readback_records':records,'live_readback_records':parse_throttle(live_throttle,4),'live_readback_sha256':hashlib.sha256(live_throttle.encode()).hexdigest()},
 'slurm':account,'squeue':queue,'formal_isolation':{'routes_checked':len(state['routes']),'diagnostic_routes':0,'state_snapshot_sha256':hashlib.sha256(state_bytes).hexdigest()},
 'files_sha256':files,'slot_files_sha256':slot_files,'prefix_sha256':sha(prefix_path),'source_trace_sha256':sha(Path(prefix['source_trace'])),
 'source_files_sha256':{n:sha(Path('scripts/pi05')/n) for n in [*sources,'residency_slot.py']},'verifier_sha256':sha(Path(__file__)),
 'conclusion':'The original 38-step prefix did not reproduce the native rendering failure in either arm. This is not evidence that the root cause has been repaired.',
 'limitations':['Sequential A/B, one replay per arm, with state-read hooks and resource sampling.','B is a freshly warmed idle model server with zero real predictions; previous multi-episode model input history, concurrent inference, timing and transient node load were not reconstructed.','Resource measurements are sampled, not a proof of unsampled instantaneous peaks.','Only diagnostic outputs and current formal route isolation were verified; no official result was reclassified.']}
with (D/'review.json').open('x') as f:json.dump(review,f,indent=2);f.write('\n')
print(json.dumps({'review':str(D/'review.json'),'sha256':sha(D/'review.json'),'files':len(files),'summary_hashes':len(summary['files_sha256']),'arms':arms,'residency':review['residency'],'capacity':review['capacity']},indent=2))
