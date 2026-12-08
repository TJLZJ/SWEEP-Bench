"""Explicit four-cell budget supplement; never edits the frozen recovery plan.

Preparation is CPU only. GPU launch additionally requires an external root
activation bound to the independent review and completed dynamic diagnostic.
There is one submission intent for exactly four indices, with no retry API.
"""
import argparse
from contextlib import ExitStack, contextmanager
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time

REPO = Path('/shared/home/jianzhongchen/Projects/SWEEP-Bench')
F = Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343')
R = F / 'recovery-v1'
S = R / 'four-cell-supplement-v1'
PARTIAL = R / 'partial-230-v1'
TARGETS = [32, 33, 73, 221]
PLAN_SHA = '8458d86c6144966cfbeb59a0130f0be9f80605ad4d705f708f16091ad862204f'
STAGE_SHA = '728e0c6a3e7b74ed37a9a05c334fd03e699bd7669053dcd7a73df59c493a5e3d'
EXPECTED_FAILURES = {
    ('194482',32):('stalled',75), ('211976',32):('stalled',75),
    ('194482',33):('stalled',75), ('211976',33):('stalled',75),
    ('194482',73):('command_failed',1), ('211976',73):('command_failed',1),
    ('194482',221):('stalled',75), ('211976',221):('stalled',75),
}
PROTOCOL = '38b1dfb04ce9b5ca9257c9b2bcb7ee520509d38350d85bcfbfdd56873d004c2b'
CHECKPOINT = 'b0cd6733571218855cd26eb16ab05668db670a17cc9a6816d7159f0ae2507c88'
TERMINAL = {'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','BOOT_FAIL','OUT_OF_MEMORY','PREEMPTED','DEADLINE','REVOKED'}
DYNAMIC_REVIEW = Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/diagnostics/dynamic-readback-59-v1/212186/runtime-review.json')
DYNAMIC_REVIEW_SHA = '42fc6d9b57e9b6e7c2dad9bd82eef530da4312b9c067a93b131dbb34f20317ce'
RUNTIME_MANIFEST = REPO/'.tmp/cpu-readback-compat-v1/manifest.json'
RUNTIME_MANIFEST_SHA = '81b30f143211a1ba602c2259b6c91a2bdfd300310c3631a4c1d6f88fc83bfe55'
ACTIVE = {'PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED','REQUEUED','RESIZING','REQUEUE_HOLD','SIGNALING','STAGE_OUT'}
OLD_JOBS = {'169457': [0], '169476': list(range(1,234))}
LOCKS = [F/'dispatcher.lock', R/'dispatcher.lock', R/'capacity8/observer.lock']


def require(ok, message):
    if not ok: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()


def save(path, data):
    """Create-only durable receipt/profile: never truncate an older attempt."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def state_save(value):
    from queue_train import atomic
    atomic(S/'state.json',value)


def original():
    sys.path.insert(0,str(REPO/'scripts/pi05'))
    import recover_formal as rf
    return rf


def query(argv):return subprocess.check_output(argv,text=True,timeout=60)


def parse_accounting(text, expected):
    found={}
    for line in text.splitlines():
        if not line.strip():continue
        fields=line.split('|');require(len(fields)>=7,'Truncated accounting')
        key=fields[0].strip();require(key in expected and key not in found,'Unexpected/duplicate/collapsed job')
        status=fields[1].strip().split()[0].rstrip('+')
        require(status in TERMINAL,'Nonterminal or unknown historical job')
        found[key]={'state':status,'exit':fields[2].strip(),'submit':fields[3].strip(),'start':fields[4].strip(),'end':fields[5].strip(),'elapsed':fields[6].strip()}
    require(set(found)==set(expected),'Missing accounting rows')
    return found


def validate_original_cancelled(history):
    for index in TARGETS:
        row=history['rows'][f'169476_{index}']
        require(row['state']=='CANCELLED' and row['exit']=='0:0' and row['start']=='None' and row['elapsed']=='00:00:00','Original cancelled-before-start history drift')


def history_jobs():
    require({f.parent.name for f in R.glob('batch-*/receipt.json')}=={'batch-1','batch-2'},'Unexpected historical recovery batch')
    require(read(R/'batch-1/receipt.json')['job_id']=='194482' and read(R/'batch-2/receipt.json')['job_id']=='211976','Historical receipt changed')
    return dict(OLD_JOBS,**{read(R/f'batch-{n}/receipt.json')['job_id']:read(R/f'batch-{n}/receipt.json')['indices'] for n in (1,2)})


def historical_accounting():
    jobs=history_jobs(); expected={f'{job}_{i}' for job,indices in jobs.items() for i in indices}
    text=query(['sacct','--array','-X','-n','-P','-j',','.join(jobs),'-o','JobID%64,State%40,ExitCode,Submit,Start,End,Elapsed'])
    return {'jobs':jobs,'raw':text,'rows':parse_accounting(text,expected)}


def unique_routes(routes, expected):
    require(set(map(int,routes))==set(expected),'Incorrect route population')
    require(len({str(Path(v['result']).resolve()) for v in routes.values()})==len(routes),'Duplicate result path')
    for k,v in routes.items():
        require(v['index']==int(k) and v['episodes']==50 and len(v['artifact_sha256'])==154,'Invalid route identity/count')
        require('results.json' in v['artifact_sha256'],'Missing result SHA')


def validate_partial():
    require(sha(R/'plan.json')==PLAN_SHA and sha(PARTIAL/'partial-stage.json')==STAGE_SHA,'Frozen stage drift')
    stage=read(PARTIAL/'partial-stage.json'); bundle=read(PARTIAL/'routes.json');routes=bundle['routes']
    require(stage['status']=='validated_partial' and stage['missing_indices']==TARGETS and stage['cells']==230 and stage['episodes']==11500,'Wrong partial stage')
    require(stage['protocol_id']==PROTOCOL and stage['checkpoint_id']==CHECKPOINT,'Identity mismatch')
    for name,digest in stage['files_sha256'].items():require(sha(PARTIAL/name)==digest,'Partial file drift')
    for name,digest in stage['source_sha256'].items():require(sha(name)==digest,'Stage provenance drift')
    unique_routes(routes,set(range(234))-set(TARGETS))
    base=read(R/'state.json');plan=read(R/'plan.json');evidence=read(PARTIAL/'validation-evidence.json')
    require(len(base['routes'])==210 and base['status']=='needs_attention','Old state changed')
    require(bundle['base_formal_state_sha256']==sha(R/'state.json'),'Old state SHA mismatch')
    require(bundle['new20_validation_sha256']==sha(R/'batch2-terminal-results-audit.json'),'New20 evidence mismatch')
    require(evidence['new20_validate_cell_passed'] is True and evidence['original15_unchanged'] is True,'Incomplete stage validation')
    require(all(routes[k]==v for k,v in base['routes'].items()),'Prior210 changed')
    require(all(routes[k]==v for k,v in plan['preserved_routes'].items()),'Original15 changed')
    require(len(plan['preserved_routes'])==15,'Original15 scope drift')
    return routes


def failure_evidence(rf,c,index,job):
    attempt=R/'attempts'/f'{job}_{index}'; exit=read(attempt/'exit.json')
    path=rf.result_path(c,job,index).parent
    require(not (path/'results.json').exists(),'Complete cell cannot receive retry')
    failure=read(path/'failure.json'); count=failure['completed_episodes']
    require(failure['requested_episodes']==50 and 0<=count<50,'Not an incomplete infrastructure attempt')
    worker=path/'workers'/f'episode_{count:04d}';log=path/'workers'/f'episode_{count:04d}.log'
    trace=worker/'trace.jsonl'; initial=worker/'initial-states.jsonl'
    files=[attempt/'started.json',attempt/'exit.json',attempt/'resources.jsonl',path/'failure.json',trace,initial,log]
    if (path/'progress.json').exists():files.append(path/'progress.json')
    files+=sorted((worker/'initial-images').glob('*.png'))
    require(len(list((worker/'initial-images').glob('*.png')))==2,'Missing failure initial RGB')
    stacks=sorted((attempt/'diagnostics').glob('*.stack.log'))
    kind,rc=EXPECTED_FAILURES[(job,index)]
    if kind=='command_failed':
        require(exit['returncode']==1 and exit['status']=='command_failed','DeviceLost status drift')
        require('vk::Device::waitForFences: ErrorDeviceLost' in log.read_text()[-2000:] and 'get_picture_cuda' in log.read_text(),'Exact terminal native signature absent')
    else:
        require(exit['returncode']==75 and exit['status']=='stalled','Watchdog status drift')
        require(any('get_picture_cuda' in f.read_text() or 'render_camera.py' in f.read_text() for f in stacks),'Missing camera stall stack')
        files.extend([attempt/'watchdog.json',attempt/'diagnostics/stall.json'])
    files+=stacks
    return {'job_id':job,'index':index,'slurm_expected':['FAILED',f'{rc}:0'],
            'output':str(path),'complete_result_absent':True,'completed_partial_episodes':count,
            'files_sha256':{str(p):sha(p) for p in files}}


def old_attempt_evidence(rf,c,index):
    root=rf.result_path(c,'169476',index).parent
    names=['results.json','progress.json','failure.json','initial-states.jsonl','trace.jsonl']
    return {'job_id':'169476','index':index,'output':str(root),'output_exists':root.exists(),
            'file_presence':{x:(root/x).exists() for x in names},
            'files_sha256':{str(root/x):sha(root/x) for x in names if (root/x).is_file()}}


def prepare():
    rf=original();plan,c=rf.validate_plan(R/'plan.json');routes=validate_partial()
    history=historical_accounting(); failures={}
    validate_original_cancelled(history)
    require(sha(RUNTIME_MANIFEST)==RUNTIME_MANIFEST_SHA,'Runtime provenance changed')
    runtime=read(RUNTIME_MANIFEST)['source_files']
    for f,h in runtime.items():require(sha(f)==h,'Original runtime source changed')
    from checkpoint_manifest import verify
    require(verify(Path(c['checkpoint']),full=True)['checkpoint_id']==CHECKPOINT,'Checkpoint bytes changed')
    for index in TARGETS:
        failures[str(index)]=[failure_evidence(rf,c,index,job) for job in ('194482','211976')]
        for f in failures[str(index)]:
            row=history['rows'][f"{f['job_id']}_{index}"]
            require([row['state'],row['exit']]==f['slurm_expected'],'Failure accounting disagrees')
    protected=[R/'plan.json',R/'code.json',R/'state.json',R/'stopped.json',F/'contract.json',Path(c['matrix']),
        PARTIAL/'partial-stage.json',PARTIAL/'routes.json',PARTIAL/'validation-evidence.json',PARTIAL/'pairing-readback.json',
        R/'batch1-terminal-audit.json',R/'batch2-terminal-results-audit.json',R/'capacity8/state.json',R/'capacity8/authorized.json']
    for n in (1,2):protected += [R/f'batch-{n}/intent.json',R/f'batch-{n}/receipt.json']
    protected += [R/'second-attempt-failures'/f'211976_{i}.json' for i in TARGETS]
    profile={'schema':1,'scope':'four_named_cells_one_additional_original_protocol_submission','targets':TARGETS,
        'parent_plan_sha256':PLAN_SHA,'partial_stage_sha256':STAGE_SHA,'protocol_id':PROTOCOL,'checkpoint_id':CHECKPOINT,
        'budget':{'parent_max_new_attempts':2,'target_max_new_attempts':3,'additional_submissions_per_target':1,'all_other_cells_max_new_attempts':2,
                  'original_history_separately_counted':True,'no_retry_after_unknown_or_cancelled_submission':True},
        'schedule':{'partition':'gpu','exclude_nodes':['node2','node3'],'array_concurrency':4,'gpu':1,'cpu':8,'memory':'64G','time':'04:00:00','no_requeue':True},
        'protected_files_sha256':{str(p):sha(p) for p in protected},'partial_routes_sha256':sha(PARTIAL/'routes.json'),
        'preserved_cells':230,'preserved_episodes':11500,'history':history,'failure_evidence':failures,
        'old_attempt_evidence':{str(i):old_attempt_evidence(rf,c,i) for i in TARGETS},
        'unchanged_runtime_sources_sha256':runtime,'runtime_provenance_manifest_sha256':RUNTIME_MANIFEST_SHA,
        'reason':'Two exact native infrastructure failures for each target; no complete target result. Existing 230 routes retained without SR selection.',
        'preparation_only':True,'gpu_activation_requires_separate_root_authorization':True}
    # Verify all prior artifacts once before sealing; profile binds their digest map via routes.json.
    for route in routes.values():rf.preserved(route)
    save(S/'profile.json',profile)
    print(json.dumps({'profile':str(S/'profile.json'),'sha256':sha(S/'profile.json'),'gpu_submitted':False}))


def validate_profile(full_artifacts=False):
    p=read(S/'profile.json');require(p['schema']==1 and p['targets']==TARGETS,'Supplement scope drift')
    require(p['budget']=={'parent_max_new_attempts':2,'target_max_new_attempts':3,'additional_submissions_per_target':1,'all_other_cells_max_new_attempts':2,'original_history_separately_counted':True,'no_retry_after_unknown_or_cancelled_submission':True},'Budget drift')
    require(p['schedule']=={'partition':'gpu','exclude_nodes':['node2','node3'],'array_concurrency':4,'gpu':1,'cpu':8,'memory':'64G','time':'04:00:00','no_requeue':True},'Placement/resource drift')
    require(p['parent_plan_sha256']==PLAN_SHA and p['partial_stage_sha256']==STAGE_SHA and p['protocol_id']==PROTOCOL and p['checkpoint_id']==CHECKPOINT,'Frozen identity drift')
    for f,h in p['protected_files_sha256'].items():require(sha(f)==h,'Protected evidence drift: '+f)
    require(sha(RUNTIME_MANIFEST)==RUNTIME_MANIFEST_SHA and p['unchanged_runtime_sources_sha256']==read(RUNTIME_MANIFEST)['source_files'],'Runtime identity drift')
    for f,h in p['unchanged_runtime_sources_sha256'].items():require(sha(f)==h,'Original SDK/source changed')
    rf=original();plan,c=rf.validate_plan(R/'plan.json');routes=validate_partial()
    require(sha(PARTIAL/'routes.json')==p['partial_routes_sha256'],'Route bundle drift')
    validate_original_cancelled(p['history'])
    for i in TARGETS:
        expected=[failure_evidence(rf,c,i,j) for j in ('194482','211976')]
        require(p['failure_evidence'][str(i)]==expected,'Failure evidence changed')
        require(p['old_attempt_evidence'][str(i)]==old_attempt_evidence(rf,c,i),'Original historical attempt changed')
    if full_artifacts:
        from checkpoint_manifest import verify
        require(verify(Path(c['checkpoint']),full=True)['checkpoint_id']==CHECKPOINT,'Checkpoint bytes changed')
        for route in routes.values():rf.preserved(route)
    return p,rf,c,routes


def validate_activation():
    a=read(S/'authorization.json'); review=read(S/'review.json')
    require(a['enabled'] is True and a['root_authorized'] is True,'Not activated')
    require(a['profile_sha256']==sha(S/'profile.json') and a['review_sha256']==sha(S/'review.json'),'Activation identity drift')
    require(review['status']=='passed' and review['profile_sha256']==a['profile_sha256'] and review['source_sha256']==sha(__file__),'Independent review mismatch')
    gate=Path(a['dynamic_diagnostic_review']);require(gate==DYNAMIC_REVIEW and a['dynamic_diagnostic_review_sha256']==DYNAMIC_REVIEW_SHA and sha(gate)==DYNAMIC_REVIEW_SHA,'Dynamic completion evidence changed')
    dynamic=read(gate)
    require(dynamic['status']=='passed' and dynamic['job_id']=='212186' and dynamic['independent_npz_array_bit_comparison_all_60_pairs'] is True,'Dynamic independent gate missing')
    require(a['dynamic_diagnostic_complete'] is True and a['dynamic_diagnostic_job']=='212186','Dynamic gate incomplete')
    return a


@contextmanager
def scheduler_locks():
    with ExitStack() as stack:
        for path in LOCKS:
            f=stack.enter_context(path.open('r'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def live_gate(a,p):
    require(not query(['squeue','-h','-u','jianzhongchen','-o','%i|%T']).strip(),'Owned queue must be empty before new submission')
    history=historical_accounting();require(history['rows']==p['history']['rows'],'Historical task state changed')
    job=str(a['dynamic_diagnostic_job'])
    text=query(['sacct','-X','-n','-P','-j',job,'-o','JobID%64,State%40,ExitCode,Submit,Start,End,Elapsed'])
    row=parse_accounting(text,{job})[job];require(row['state']=='COMPLETED' and row['exit']=='0:0','Dynamic diagnostic not successfully terminal')
    require(read(R/'capacity8/state.json')['status']=='paused','Capacity observer not paused')
    for f in (R/'capacity8').glob('[0-9]*/intent.json'):
        result=f.parent/'result.json';require(result.exists() and read(result)['receipt_sha256']==read(f)['receipt_sha256'],'Pending capacity mutation')
    nodes=query(['sinfo','-N','-h','-p','gpu','-o','%N|%T'])
    require({x.split('|')[0] for x in nodes.splitlines()}=={'node2','node3','node4','node5'},'Partition membership changed')
    return {'history':history,'dynamic':row,'nodes':nodes,'owned_queue_empty':True,'time':time.time()}


def command():
    worker=[str(REPO/'.venv/bin/python'),str(Path(__file__).resolve()),'worker']
    return ['sbatch','--parsable','--partition=gpu','--exclude=node2,node3','--array=32,33,73,221%4','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time=04:00:00','--no-requeue',
            '--chdir='+str(REPO),'--job-name=sweep-four-cell-supplement-v1','--comment=supplement-profile-'+sha(S/'profile.json'),
            '--output=/shared/public/%u/SWEEP-Bench/logs/%x-%A_%a.log','--wrap=exec '+shlex.join(worker)]


def submit(a,p,stopped):
    require(not (S/'intent.json').exists() and not (S/'receipt.json').exists(),'Existing intent/receipt: never resubmit')
    live=live_gate(a,p);require(not stopped(),'Paused before intent')
    argv=command();save(S/'intent.json',{'profile_sha256':sha(S/'profile.json'),'review_sha256':sha(S/'review.json'),
        'authorization_sha256':sha(S/'authorization.json'),'source_sha256':sha(__file__),'indices':TARGETS,'new_recovery_attempt':3,
        'argv':argv,'live_gate':live,'time':time.time()})
    require(not stopped(),'Paused after intent: no submit; manual reconciliation only')
    try:resp=subprocess.run(argv,text=True,capture_output=True,timeout=120)
    except BaseException as exc:
        save(S/'submission-unknown.json',{'type':type(exc).__name__,'no_retry':True});raise
    save(S/'submission-response.json',{'returncode':resp.returncode,'stdout':resp.stdout,'stderr':resp.stderr})
    require(resp.returncode==0 and resp.stdout.strip().isdecimal(),'Unknown receipt; never resubmit')
    receipt={'job_id':resp.stdout.strip(),'indices':TARGETS,'profile_sha256':sha(S/'profile.json'),'review_sha256':sha(S/'review.json'),
             'authorization_sha256':sha(S/'authorization.json'),'intent_sha256':sha(S/'intent.json'),'response_sha256':sha(S/'submission-response.json'),
             'source_sha256':sha(__file__),'new_recovery_attempt':3,'time':time.time()}
    save(S/'receipt.json',receipt);return receipt


def validate_receipt():
    r=read(S/'receipt.json');i=read(S/'intent.json')
    require(r['indices']==TARGETS and r['new_recovery_attempt']==3 and str(r['job_id']).isdigit(),'Receipt scope mismatch')
    for key,path in [('profile_sha256','profile.json'),('review_sha256','review.json'),('authorization_sha256','authorization.json'),('intent_sha256','intent.json'),('response_sha256','submission-response.json')]:
        require(r[key]==sha(S/path),'Receipt identity mismatch')
    require(r['source_sha256']==sha(__file__) and i['argv']==command(),'Entry/argv drift')
    response=read(S/'submission-response.json');require(response['returncode']==0 and response['stdout'].strip()==r['job_id'],'Invalid submission response')
    return r


def worker():
    # sbatch can start before its durable receipt arrives. Wait only for this one receipt.
    deadline=time.monotonic()+120
    while not (S/'receipt.json').exists() and time.monotonic()<deadline:time.sleep(.2)
    a=validate_activation();p,rf,c,routes=validate_profile();r=validate_receipt()
    require(os.environ.get('SLURM_ARRAY_JOB_ID')==r['job_id'] and int(os.environ['SLURM_ARRAY_TASK_ID']) in TARGETS,'Wrong Slurm worker identity')
    require(os.environ.get('SLURMD_NODENAME') in ('node4','node5'),'Wrong node')
    require(int(os.environ.get('SLURM_RESTART_COUNT','0'))==0,'Requeue forbidden')
    argv=[str(REPO/'.venv/bin/python'),str(REPO/'scripts/pi05/recovery_monitor.py'),'--contract',str(F/'contract.json'),'--digest',sha(F/'contract.json'),'--code',str(R/'code.json')]
    os.execv(argv[0],argv)


def job_rows(job):
    """Active queries are allowed; unlike historical gate, this does not require terminal."""
    text=query(['sacct','--array','-X','-n','-P','-j',job,'-o','JobID%64,State%40,ExitCode'])
    out={}
    for line in text.splitlines():
        if not line.strip():continue
        key,status,exit,*_=line.split('|');m=re.fullmatch(re.escape(job)+r'_(\d+)',key)
        require(m and int(m[1]) in TARGETS and int(m[1]) not in out,'Ambiguous current accounting')
        status=status.split()[0].rstrip('+');require(status in ACTIVE|TERMINAL,'Unknown current job state')
        out[int(m[1])]=(status,exit)
    return out


def validate_new_routes(rf,c,accepted,receipt,complete=False):
    require(set(map(int,accepted))<=set(TARGETS),'Unexpected new route index')
    if complete:require(set(map(int,accepted))==set(TARGETS),'Four complete cells required')
    for k,v in accepted.items():
        require(v['job_id']==receipt['job_id'] and v['index']==int(k),'New route job/index identity drift')
        require(Path(v['result']).resolve()==rf.result_path(c,receipt['job_id'],int(k)).resolve(),'New route output path drift')


def publish(path,data):
    """Idempotent immutable final publication; incomplete staging is never final."""
    path=Path(path)
    content=data if isinstance(data,bytes) else (json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if path.exists():
        require(path.read_bytes()==content,'Previously published final file changed: '+path.name);return
    name=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.pending-',delete=False) as f:
            name=Path(f.name);f.write(content);f.flush();os.fsync(f.fileno())
        try:os.link(name,path)
        except FileExistsError:require(path.read_bytes()==content,'Concurrent final drift')
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if name is not None:name.unlink(missing_ok=True)


def finalize(p,rf,c,routes,accepted,receipt,terminal):
    validate_new_routes(rf,c,accepted,receipt,complete=True)
    validate_original_cancelled(p['history'])
    merged=dict(routes);merged.update(accepted);unique_routes(merged,range(234))
    for k,v in routes.items():require(merged[k]==v,'Preserved route changed')
    for v in merged.values():rf.preserved(v)
    from summarize import aggregate
    summary=aggregate([Path(merged[str(i)]['result']) for i in range(234)],50,'formal');rf.validate_summary_identity(summary,c)
    require(len(summary['combined_seed_batches'])==78 and all(x['n']==150 for x in summary['combined_seed_batches']),'Incomplete pooled matrix')
    out=S/'final'
    if (out/'complete.json').exists():
        prior=read(out/'complete.json')
        require(prior['profile_sha256']==sha(S/'profile.json') and prior['receipt_sha256']==sha(S/'receipt.json'),'Final identity drift')
        for f,h in prior['files_sha256'].items():require(sha(out/f)==h,'Final report drift')
        require(read(out/'routes.json')==merged,'Final route drift');return
    out.mkdir(exist_ok=True)
    budget={'profile_sha256':sha(S/'profile.json'),'receipt_sha256':sha(S/'receipt.json'),'original_history':p['history'],
            'target_new_recovery_submissions':{str(i):['194482','211976',receipt['job_id']] for i in TARGETS},
            'target_total_historical_submissions':{str(i):['169476','194482','211976',receipt['job_id']] for i in TARGETS},
            'original_cancelled_is_not_counted_as_proven_completed_evaluation':True,'all_other_cells_new_submissions_at_most':2,
            'third_attempt_terminal':terminal,'verified':True,'no_failed_partial_spliced':True,'no_sr_selection':True}
    publish(out/'routes.json',merged);publish(out/'summary.json',summary);publish(out/'budget-history.json',budget)
    csv_buffer=io.StringIO(newline='');w=csv.DictWriter(csv_buffer,fieldnames=list(summary['cells'][0]));w.writeheader();w.writerows(summary['cells'])
    publish(out/'summary.csv',csv_buffer.getvalue().encode())
    publish(out/'complete.json',{'status':'complete_pending_independent_review','cells':234,'episodes':11700,'preserved_cells':230,
        'protocol_id':PROTOCOL,'checkpoint_id':CHECKPOINT,'profile_sha256':sha(S/'profile.json'),'review_sha256':sha(S/'review.json'),
        'authorization_sha256':sha(S/'authorization.json'),'receipt_sha256':sha(S/'receipt.json'),
        'files_sha256':{x:sha(out/x) for x in ['routes.json','summary.json','summary.csv','budget-history.json']}})


def follow(p,rf,c,routes,receipt,stopped):
    state=read(S/'state.json') if (S/'state.json').exists() else {'status':'following','accepted':{},'failed':{}}
    state.setdefault('accepted',{});state.setdefault('failed',{})
    require(not set(state['accepted']) & set(state['failed']),'Duplicate accepted/failed state')
    require(set(map(int,state['accepted']))<=set(TARGETS) and set(map(int,state['failed']))<=set(TARGETS),'State population drift')
    if state['accepted'] or state['failed']:
        require(state.get('receipt_sha256')==sha(S/'receipt.json'),'Cached state receipt drift')
    validate_new_routes(rf,c,state['accepted'],receipt)
    job=receipt['job_id']; delay=30
    while not stopped():
        try:
            rows=job_rows(job);queue=query(['squeue','-h','-j',job,'-o','%i|%T']) if len(rows)<4 or any(s not in TERMINAL for s,e in rows.values()) else query(['squeue','-h','-u','jianzhongchen','-o','%i|%T'])
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired,OSError) as e:
            state.update(status='waiting_accounting',error=type(e).__name__,delay_seconds=delay);state_save(state)
            for _ in range(delay):
                if stopped():break
                time.sleep(1)
            delay=min(delay*2,120);continue
        delay=30
        for i,(status,exit) in rows.items():
            if stopped():break
            key=str(i)
            if key in state['accepted'] or key in state['failed']:continue
            if status=='COMPLETED' and exit=='0:0':
                try:state['accepted'][key]=rf.validate_cell(c,job,i)
                except Exception as e:state['failed'][key]={'state':status,'exit':exit,'validation_error':repr(e),'no_retry':True}
            elif status in TERMINAL:state['failed'][key]={'state':status,'exit':exit,'no_retry':True}
        state.update(status='following',rows=rows,receipt_sha256=sha(S/'receipt.json'));state_save(state)
        own=[x for x in queue.splitlines() if x.split('|')[0]==job or x.split('|')[0].startswith(job+'_')]
        if not stopped() and len(rows)==4 and all(s in TERMINAL for s,e in rows.values()) and not own:
            terminal={'job_id':job,'rows':rows,'offqueue':True,'time':time.time()}
            if not (S/'terminal.json').exists():save(S/'terminal.json',terminal)
            else:
                old=read(S/'terminal.json');require(old['job_id']==job and {str(k):list(v) for k,v in rows.items()}==old['rows'] and old['offqueue'] is True,'Terminal receipt drift');terminal=old
            if state['failed']:state.update(status='needs_attention',automatic_retry=False)
            else:
                validate_profile();finalize(p,rf,c,routes,state['accepted'],receipt,terminal);state.update(status='complete_pending_independent_review')
            state_save(state);return
        for _ in range(30):
            if stopped():break
            time.sleep(1)
    state.update(status='paused',submitted_job_preserved=True);state_save(state)


def dispatch(mode):
    require(os.environ.get('TMUX'),'Run only under tmux')
    S.mkdir(parents=True,exist_ok=True);cancel={'signal':None}
    def stop(sig,frame):cancel['signal']=sig
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    stopped=lambda:cancel['signal'] is not None
    with (S/'observer.lock').open('a') as lock,scheduler_locks():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            a=validate_activation();p,rf,c,routes=validate_profile(full_artifacts=(mode=='launch'))
            require(not stopped(),'Paused during validation')
            receipt=submit(a,p,stopped) if mode=='launch' else validate_receipt()
            follow(p,rf,c,routes,receipt,stopped)
        except Exception as exc:
            current=read(S/'state.json') if (S/'state.json').exists() else {}
            current.update(status='paused' if stopped() else 'needs_attention',error=repr(exc),submitted_jobs_preserved=True,automatic_retry=False)
            state_save(current);raise


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('mode',choices=['prepare','validate','launch','follow','worker']);a=arg.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='validate':validate_profile();print('profile validated; no GPU submission')
    elif a.mode=='worker':worker()
    else:dispatch(a.mode)
