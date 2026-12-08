"""Read-only CPU audit; creates only the independent runtime-review.json."""
import datetime
import fcntl
import json
import re
import subprocess
from pathlib import Path
import runner as r
import launch_once as l

O = r.OUTPUT_ROOT / '212155'
L = r.OUTPUT_ROOT / 'launch-v1'
W = O / 'worker'
MANIFEST = '81b30f143211a1ba602c2259b6c91a2bdfd300310c3631a4c1d6f88fc83bfe55'
REVIEW = 'abe5411e0919d24bf8de0e538a7b9ee3f4482d3d1ba6b2c6bf435671f5597cb7'
LR = 'dc79e9028b16300743fb01fb6fb246ff48b5b5d0c515e6759980f3edf6dbff93'
def query(args): return subprocess.check_output(args, text=True, timeout=60)
def lines(p): return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def stat(p):
    s=p.stat();return [s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_ino]

m = r.validate_manifest(r.HERE/'manifest.json', MANIFEST)
assert r.sha(r.HERE/'review.json') == REVIEW
assert r.sha(r.HERE/'launcher-review.json') == LR
launch_review = r.read(r.HERE/'launcher-review.json')
assert launch_review['launcher_sha256'] == r.sha(l.__file__)
identity=r.read(O/'identity.json')
assert identity['job']=='212155' and identity['manifest_sha256']==MANIFEST and identity['review_sha256']==REVIEW
assert identity['worker_environment']==r.WORKER_ENV
intent=r.read(L/'intent.json');receipt=r.read(L/'receipt.json');response=r.read(L/'submission-response.json')
assert receipt['job_id']=='212155' and receipt['intent_sha256']==r.sha(L/'intent.json') and receipt['response_sha256']==r.sha(L/'submission-response.json')
assert response['returncode']==0 and response['stdout'].strip()=='212155'
assert intent['manifest_sha256']==MANIFEST and intent['review_sha256']==REVIEW and intent['launcher_review_sha256']==LR
assert intent['launcher_sha256']==r.sha(l.__file__)
assert r.sha(intent['gate'])==intent['gate_sha256']
for path,digest in r.read(intent['gate'])['evidence_files'].items(): assert r.sha(path)==digest
for arg in ['--partition=gpu','--nodelist=node5','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time=00:45:00','--no-requeue']:
    assert arg in intent['argv']
assert set(map(int,intent['live_gate']['cells']))==l.INDICES
assert not intent['live_gate']['own_queue'].strip()
assert len(list(r.OUTPUT_ROOT.glob('launch-*/intent.json')))==1
assert not (L/'submission-unknown.json').exists()
offqueue=r.read(L/'offqueue.json');assert offqueue['job_id']=='212155' and not offqueue['squeue'].strip()
ref=r.read(r.HERE/'fixture/initial-states.jsonl');gate=r.read(W/'initial-gate.json')
assert gate=={'passed':True,'rgb_exact':True,'initial_state_sha256':ref['initial_state_sha256']}
assert r.state_sha(ref['state'])==ref['initial_state_sha256']
gpu=r.read(W/'gpu.json');assert gpu['cuda_device']=='cuda:0' and gpu['pci']=='0000:98:00.0'
assert gpu['uuid']=='ff7d13ac-eefe-afd4-15c8-6c5f23c4feb9'
raw_count=transformed_count=0;camera_summary={}
def compare(v):
    assert all(v[k] is True for k in ['passed','bytes_equal','metadata_equal','nonfinite_equal'])
    assert v['original']==v['candidate']
    a=v['original'];assert re.fullmatch('[0-9a-f]{64}',a['data_sha256'])
    assert a['metadata']['device']=='cuda:0' and a['metadata']['layout']=='torch.strided'
    return a
for camera,textures in m['expected_textures'].items():
    v=r.read(W/f'camera-{camera}.json');assert v['passed'] and set(v['texture_order'])==set(textures)
    assert set(v['raw'])==set(v['transformed'])==set(textures)
    cfg=m['camera_identity'][camera];records={}
    for name in textures:
        a=compare(v['raw'][name]);raw_count+=1
        assert a['metadata']['shape']==[1,cfg['height'],cfg['width'],4]
        expected=('torch.uint8' if name=='Color' else 'torch.int16') if camera=='hand_camera' else 'torch.float32'
        assert a['metadata']['dtype']==expected
        expected_modalities={'rgb'} if name=='Color' else ({'depth','position','segmentation'} if name=='PositionSegmentation' else {'depth','position'})
        assert set(v['transformed'][name])==expected_modalities
        for modal,entry in v['transformed'][name].items():compare(entry);transformed_count+=1
        records[name]={'metadata':a['metadata'],'sha256':a['data_sha256'],'modalities':sorted(expected_modalities)}
    camera_summary[camera]=records
assert raw_count==10 and transformed_count==16
events=lines(W/'events.jsonl');assert len(events)==40
assert all(a['monotonic_ns']<b['monotonic_ns'] for a,b in zip(events,events[1:]))
for camera in m['expected_textures']:
    v=r.read(W/f'camera-{camera}.json');order=v['texture_order']
    expected=[('cuda_get_picture','enter',order),('cuda_get_picture','returned',order)]
    for name in order:expected += [('cpu_get_picture','enter',name),('cpu_get_picture','returned',name),('cpu_owned_to_cuda','returned',name)]
    assert [(x['operation'],x['phase'],x['texture']) for x in events if x['camera']==camera]==expected
progress=lines(W/'progress.jsonl');assert len(progress)==5 and {x['camera'] for x in progress}==set(m['expected_textures'])
assert all(x['comparison_passed'] is True for x in progress)
result=r.read(W/'result.json');assert result['passed'] and result['physics_unchanged'] and result['actions']==0 and not result['policy_loaded']
assert result['same_frame_only'] and not result['formal_result'] and not result['root_cause_fixed']
assert r.read(W/'exit.json')['returncode']==0 and r.read(O/'compatibility.json')['passed']
assert not (W/'stall.json').exists() and all(p.stat().st_size==0 for p in W.glob('*.stack.log'))
accounting=query(['sacct','-n','-P','-j','212155','-o','JobID,State,ExitCode,NodeList,Elapsed,AllocTRES%120'])
rows=[x.split('|') for x in accounting.splitlines() if x.strip()]
assert {x[0] for x in rows}=={'212155','212155.batch','212155.extern'}
assert all(x[1:4]==['COMPLETED','0:0','node5'] for x in rows)
assert all('cpu=8' in x[5] and 'gres/gpu=1' in x[5] and 'mem=64G' in x[5] for x in rows)
queue=query(['squeue','-h','-u','jianzhongchen','-o','%i|%T|%j|%N']);assert not queue.strip()
with l.hold_scheduler_locks(): pass
with (L/'lock').open('r') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
state=r.read(l.FORMAL_ROOT/'recovery-v1/state.json');assert len(state['routes'])==210 and not (l.FORMAL_ROOT/'recovery-v1/complete.json').exists()
files=[p for p in O.rglob('*') if p.is_file()]+[p for p in L.iterdir() if p.is_file()]
files += [r.HERE/n for n in ['manifest.json','review.json','launcher-review.json','launch_once.py','runner.py','readback.py']]
files += [l.FORMAL_ROOT/'recovery-v1/state.json']
before={str(p):stat(p) for p in files};digests={str(p):r.sha(p) for p in files};assert before=={str(p):stat(p) for p in files}
review={'schema':1,'status':'passed','job_id':'212155','time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'scope':'Independent runtime evidence audit of one reset frame only; not native repair or formal completion',
 'manifest_sha256':MANIFEST,'runner_review_sha256':REVIEW,'launcher_review_sha256':LR,
 'raw_texture_comparisons':raw_count,'transformed_modality_comparisons':transformed_count,'cameras':camera_summary,
 'gpu':gpu,'initial_state_sha256':gate['initial_state_sha256'],'events_verified':len(events),'actions':0,
 'physics_unchanged_runtime_assertion':True,'policy_loaded':False,'formal_result':False,'root_cause_fixed':False,
 'scheduler_accounting_raw':accounting,'owned_active_queue_raw':queue,'three_scheduler_locks_and_launcher_lock_free':True,
 'runtime_files_sha256':digests,'runtime_files_stat':before,'reviewer_script_sha256':r.sha(__file__),
 'limitations':['Only seed30028 reset-frame readback compatibility observed; no dynamic actions, model residency, failure reproduction or reliability claim.',
 'Raw arrays and live physics snapshots were not persisted; independent audit checks SHA-bound runtime comparator records, full original/candidate metadata and digests, event order and successful code-bound assertions, not a fresh pixel/physics replay.',
 'Close/reap inferred from bound runner finally env.close plus supervisor cleanup/wait and COMPLETED job/batch/extern; no direct compute-node /proc inspection.',
 'Duplicate readbacks and synchronous CPU copies alter synchronization and wall time; shared Vulkan waits remain.',
 'Formal state remains210 persisted routes and separate230 partial sidecar; four missing formal cells and original retry budgets unchanged.']}
r.write(O/'runtime-review.json',review)
print(json.dumps({'review_sha256':r.sha(O/'runtime-review.json'),'raw':raw_count,'transformed':transformed_count,'files':len(files)}))
