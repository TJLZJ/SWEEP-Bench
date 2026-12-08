"""Independent CPU-only runtime audit. No scheduling or formal mutation."""
import datetime,fcntl,hashlib,json,runpy,subprocess
from pathlib import Path
import numpy as np
import runner as r
import launch_once as l
from pairing import load_png

O=r.OUTPUT_ROOT/'212186';L=r.OUTPUT_ROOT/'launch-v1'
M='eb24bb768f558f96904962e402c2cb0b04df1d53f56ddf2abfe0879f8166e59a'
R='22cb8c05825d5d6a7c260552d42f0c3a6c6d7832a544458b98df6afe2d32963a'
LR='3dad6c89b2a555bf4c8a0e8aa18eb5f22d3e004dd2d7f4e9387ea490b9fe5144'
def query(args):return subprocess.check_output(args,text=True,timeout=60)
def lines(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def stat(p):
 s=p.stat();return [s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_ino]
def digest(a):return hashlib.sha256(a.tobytes(order='C')).hexdigest()
def untype(v):
 if v['kind']=='dict':return {k:untype(x) for k,x in v['items'].items()}
 if v['kind'] in ('tuple','list'):return [untype(x) for x in v['items']]
 if 'archive_key' in v:return v['values']
 return v.get('value')

m=r.validate_manifest(r.HERE/'manifest.json',M)
assert r.sha(r.HERE/'review.json')==R and r.sha(r.HERE/'launcher-review.json')==LR
assert r.read(r.HERE/'launcher-review.json')['launcher_sha256']==r.sha(l.__file__)
identity=r.read(O/'identity.json');assert identity['job']=='212186' and identity['node']=='node5'
assert identity['manifest_sha256']==M and identity['review_sha256']==R and identity['worker_environment']==r.WORKER_ENV
intent=r.read(L/'intent.json');receipt=r.read(L/'receipt.json');response=r.read(L/'submission-response.json')
assert receipt['job_id']=='212186' and receipt['intent_sha256']==r.sha(L/'intent.json') and receipt['response_sha256']==r.sha(L/'submission-response.json')
assert response['returncode']==0 and response['stdout'].strip()=='212186'
assert intent['manifest_sha256']==M and intent['review_sha256']==R and intent['launcher_review_sha256']==LR and intent['launcher_sha256']==r.sha(l.__file__)
assert r.sha(intent['gate'])==intent['gate_sha256']
for p,d in r.read(intent['gate'])['evidence_files'].items():assert r.sha(p)==d
for flag in ('--partition=gpu','--nodelist=node5','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time=01:30:00','--no-requeue'):assert flag in intent['argv']
assert set(map(int,intent['live_gate']['cells']))==l.INDICES and not intent['live_gate']['own_queue'].strip()
assert set(intent['live_gate']['prior_diagnostic_accounting'])=={'212084','212127','212155'}
assert len(list(r.OUTPUT_ROOT.glob('launch-*/intent.json')))==1 and not (L/'submission-unknown.json').exists()
off=r.read(L/'offqueue.json');assert off['job_id']=='212186' and not off['squeue'].strip()
files=[p for p in O.rglob('*') if p.is_file()]+[p for p in L.iterdir() if p.is_file()]
files += [r.HERE/n for n in ['manifest.json','review.json','launcher-review.json','launch_once.py','runner.py','frames.py','prefix_base.py','readback.py','probe.py']]
before={str(p):stat(p) for p in files}
codes={a:r.read(O/a/'exit.json')['code'] for a in r.ARMS};assert codes=={a:0 for a in r.ARMS}
stored=r.read(O/'comparison.json');recomputed=r.collect(O,codes,m);assert stored==recomputed and stored['passed']
fb=runpy.run_path(str(r.REPO/'sweep_bench/data/frame_builder.py'))
ref=r.read(r.HERE/'failure-211976_33/initial-states.jsonl')
pngs={k:load_png(r.HERE/'failure-211976_33/initial-images'/f'30028-{k}.png',v) for k,v in ref['state']['initial_images_sha256'].items()}
original_trace=lines(r.HERE/'failure-211976_33/trace.jsonl')
assert r.base.reconstruct(original_trace)==m['prefix']
results={a:r.read(O/a/'result.json') for a in r.ARMS}
traces={a:lines(O/a/'progress.jsonl') for a in r.ARMS}
requests={a:{q['step']:q for q in r.read(O/a/'request-inputs.json')} for a in r.ARMS}
totals={'frames':0,'arrays':0,'sensor_arrays':0,'numeric_payload_bytes':0,'npz_file_bytes':0,'paired_frames':0}
physics_leaf_counts=set();per_arm={}
for arm in r.ARMS:
 assert results[arm]['original_returned_actions']==58 and results[arm]['unreturned_action_reconstructed']==59
 assert not results[arm]['policy_loaded'] and not results[arm]['formal_result']
 cov=results[arm]['original_rgb_comparison'];assert (cov['known_requests'],cov['matched_requests'],cov['unknown_requests'])==(1,1,5)
 ev=lines(O/arm/'transport-events.jsonl');child=r.read(O/arm/'child.json')
 assert len({x['thread'] for x in ev})==1 and {x['pid'] for x in ev}=={child['pid']}
 assert all(x['monotonic_ns']<y['monotonic_ns'] for x,y in zip(ev,ev[1:]))
 assert not (O/arm/'native-stack-status.json').exists() and not (O/arm/'stall.json').exists()
 assert all(p.stat().st_size==0 for p in (O/arm).glob('*.stack.log'))
 stages={s:sum(x['stage']==s and x['event']=='enter' for x in ev) for s in ('env_step','capture','readback','cpu_get_picture')}
 assert stages['env_step']==59 and stages['capture']==stages['readback']==305
 assert stages['cpu_get_picture']==(610 if arm=='cpu_owned_to_cuda' else 0)
 per_arm[arm]={'markers':len(ev),'calls':stages,'worker':child,'exit':r.read(O/arm/'exit.json')}
for step in range(60):
 loaded={}
 for arm in r.ARMS:
  entry=results[arm]['snapshots'][step];record,physics,arrays=r.frames.load_frame(O/arm,entry)
  leaves=list(r.frames.leaf_records(physics));physics_leaf_counts.add(len(leaves))
  metadata=[(n['archive_key'],n['record']) for n in leaves]+[(v['archive_key'],v) for c in record['sensors'].values() for v in c.values()]
  assert len(metadata)==len(arrays) and len(record['sensors'])==5
  for key,v in metadata:
   a=arrays[key];assert digest(a)==v['data_sha256']
   if a.dtype.kind=='f':
    for name,fn in [('nan',np.isnan),('positive_inf',np.isposinf),('negative_inf',np.isneginf)]:
     mask=fn(a);assert v['nonfinite'][name]=={'count':int(mask.sum()),'mask_sha256':digest(mask)}
  for leaf in leaves:assert leaf['values']==r.frames.safe_values(arrays[leaf['archive_key']].tolist())
  rgb={uid:arrays[v['rgb']['archive_key']][0] for uid,v in record['sensors'].items()}
  policy_rgb={'fixed_cam':fb['build_sensor_composite']({name:rgb[name] for row in fb['SENSOR_COMPOSITE_LAYOUT'] for name in row},224,224),'wrist_cam':fb['resize_rgb_to_schema'](rgb['wrist_camera'],224,224)}
  if step==0:
   assert untype(physics)==ref['state']['physics']
   for k,img in policy_rgb.items():assert np.array_equal(img,pngs[k]) and digest(img)==ref['state']['initial_images_sha256'][k]
  if step in requests[arm]:assert {k:digest(img) for k,img in policy_rgb.items()}==requests[arm][step]['rgb_sha256']
  if step>0:assert digest(policy_rgb['fixed_cam'])==traces[arm][step-1]['fixed_camera_rgb_sha256']
  totals['frames']+=1;totals['arrays']+=len(arrays);totals['sensor_arrays']+=10
  totals['numeric_payload_bytes']+=sum(x.nbytes for x in arrays.values());totals['npz_file_bytes']+=r.frames.paths(O/arm,step)[1].stat().st_size
  loaded[arm]=(physics,arrays)
 a,b=[loaded[arm] for arm in r.ARMS];assert a[0]==b[0] and set(a[1])==set(b[1])
 for key in a[1]:
  x,y=a[1][key],b[1][key];assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes()
 totals['paired_frames']+=1
assert totals['frames']==120 and totals['paired_frames']==60 and totals['sensor_arrays']==1200
gpu=stored['gpu'][r.ARMS[0]];assert gpu['uuid']=='7289f12d-4e21-7c55-1816-aedcaeb7b3e9'
acct=query(['sacct','-n','-P','-j','212186','-o','JobID,State,ExitCode,NodeList,Elapsed,AllocTRES%120'])
rows=[x.split('|') for x in acct.splitlines() if x.strip()]
assert {x[0] for x in rows}=={'212186','212186.batch','212186.extern'}
assert all(x[1:4]==['COMPLETED','0:0','node5'] for x in rows)
assert all('cpu=8' in x[5] and 'gres/gpu=1' in x[5] and 'mem=64G' in x[5] for x in rows)
queue=query(['squeue','-h','-u','jianzhongchen','-o','%i|%T|%j|%N']);assert not queue.strip()
with l.hold_scheduler_locks():pass
with (L/'lock').open('r') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
formal=l.FORMAL_ROOT/'recovery-v1';state=r.read(formal/'state.json')
assert len(state['routes'])==210 and not (formal/'complete.json').exists()
assert str(O) not in json.dumps(state['routes'])
digests={str(p):r.sha(p) for p in files};assert before=={str(p):stat(p) for p in files}
report={'schema':1,'status':'passed','scope':'Independent runtime compatibility audit of dynamic59 only; not reliability/native repair/formal completion',
 'job_id':'212186','time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'manifest_sha256':M,'runner_review_sha256':R,'launcher_review_sha256':LR,
 'totals':totals,'physics_numeric_leaf_counts':sorted(physics_leaf_counts),'per_arm':per_arm,'gpu':gpu,
 'same_gpu_between_arms':True,'same_gpu_as_original_failure':False,'comparison_recomputed_exact':True,
 'independent_npz_array_bit_comparison_all_60_pairs':True,'all_nonfinite_masks_and_hashes_recomputed':True,
 'sampled_initial_physics_matches_original_reference':True,'sampled_initial_two_RGB_images_pixel_exact_to_original_PNG':True,
 'policy_RGB_rebuilt_from_full_saved_sensors_matches_all_59_steps_and_six_requests':True,
 'original_rgb_coverage':{'known':1,'matched':1,'unknown':5},'original_returned_actions':58,'reconstructed_action':59,
 'scheduler_accounting_raw':acct,'owned_active_queue_raw':queue,'three_scheduler_locks_and_launcher_lock_free':True,
 'runtime_files_sha256':digests,'runtime_files_stat':before,'reviewer_script_sha256':r.sha(__file__),
 'formal_state_sha256':r.sha(formal/'state.json'),'formal_persisted_routes':210,'formal_complete_absent':True,
 'limitations':['Only one fixed trajectory on one allocated GPU; original failure used a different GPU UUID. Both paths completed; no original native failure reproduced.',
 'No policy/model residency/history or resource-pressure replay. Only original request0 RGB is known; requests1-5 remain unknown despite exact A/B pairing.',
 'All physics state refers to get_state_dict fields; hidden solver/contact/RNG state is not covered.',
 'Additional GPU-to-CPU snapshots, journal and NPZ IO perturb synchronization and wall timing; 16.073s/15.116s arm durations are not a valid latency comparison.',
 'Cleanup evidence is bound finally/env.close, supervisor cleanup/reap and job/batch/extern termination; no direct compute-node process inventory.',
 'No formal result, retry budget change, reliability claim or repair finding.']}
r.write(O/'runtime-review.json',report)
print(json.dumps({'review_sha256':r.sha(O/'runtime-review.json'),'totals':totals,'files':len(files)}))
