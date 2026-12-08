"""External single-submit orchestration. Does not alter numerical protocol sources."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time

REPO=Path('/shared/home/jianzhongchen/Projects/SWEEP-Bench-cpu-readback-v2')
BASE=Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/cpu-readback-v2')
PREVIOUS=BASE/'launcher-v1'
OUT=BASE/'launcher-v2'
F=BASE.parent/'formal/33a4a5a33a5da343';R=F/'recovery-v1';S=R/'four-cell-supplement-v1'
LOCKS=[F/'dispatcher.lock',R/'dispatcher.lock',R/'capacity8/observer.lock',PREVIOUS/'scope.lock']
REPLACEMENT={'job_id':'212583','indices':list(range(6)),'max_total_pilot_slurm_submissions_per_cell':2,'max_effective_core_claims_per_cell':1,'additional_startup_submissions_per_cell':1,'zero_evaluation_startup_replacement':True,'automatic_retry':False}
ZERO_REVIEW=PREVIOUS/'pilot/zero-start-independent-review.json'
PID='e57c7c687ae7aecf154f638d6cc76bc034036f27bb1f19153b0a91358bf0734e'
PREP='edca913b7f1d33773f9417c1bdb8577657e0b1e31bb79ef531f58ced6b076827'
MATRICES={'pilot':'83e5fe9759113ac505c2347ea2ff6da75f4a1f7c5079cb3d76d0d0f4b702f43b','formal':'3421e91459a5f01c3752fd3c11dbd6abce33e5bda4a757c018b84314d3f0c45a'}
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','BOOT_FAIL','OUT_OF_MEMORY','PREEMPTED','DEADLINE','REVOKED'}
ACTIVE={'PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED','REQUEUED','RESIZING','REQUEUE_HOLD','SIGNALING','STAGE_OUT'}

class IncompleteAccounting(RuntimeError):pass

def need(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def fsync_dir(p):
    fd=os.open(p,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    # Atomic no-replace publication prevents a worker observing half a receipt.
    tmp=p.with_name(p.name+f'.writing-{os.getpid()}-{time.time_ns()}')
    with tmp.open('x') as f:json.dump(d,f,sort_keys=True,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    try:os.link(tmp,p);fsync_dir(p.parent)
    finally:tmp.unlink()
def state(stage,d):
    p=OUT/stage/'state.json';tmp=p.with_name(f'state-{os.getpid()}.tmp')
    with tmp.open('w') as f:json.dump(d,f,sort_keys=True,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p);fsync_dir(p.parent)
def query(argv):return subprocess.check_output(argv,text=True,timeout=60,env={**os.environ,'SLURM_BITSTR_LEN':'1024'})
def matrix(stage):
    need(stage in MATRICES,'Unknown stage');p=BASE/'contracts'/f'{stage}.json'
    need(sha(p)==MATRICES[stage],'Matrix changed');m=read(p)
    need(m['protocol']['protocol_id']==PID and m['stage']==stage,'Wrong protocol/stage')
    return m

def accounting(jobs,terminal=True):
    raw=query(['sacct','--array','-X','-n','-P','-j',','.join(jobs),'-o','JobID%64,State%40,ExitCode'])
    expected={f'{j}_{i}' if i is not None else j for j,indices in jobs.items() for i in indices};rows={}
    for line in raw.splitlines():
        if not line.strip():continue
        key,status,code,*_=line.split('|');status=status.split()[0].rstrip('+')
        need(key in expected and key not in rows,'Unexpected/duplicate/collapsed task')
        need(status in (TERMINAL if terminal else TERMINAL|ACTIVE),'Unknown/nonterminal accounting')
        rows[key]={'state':status,'exit':code}
    if set(rows)!=expected:raise IncompleteAccounting('Accounting incomplete; no resubmission')
    return {'rows':rows,'raw':raw}
def owned_queue(jobs):
    raw=query(['squeue','-r','-h','-u','jianzhongchen','-o','%A|%i|%T'])
    own=[]
    for line in raw.splitlines():
        if not line.strip():continue
        fields=line.split('|');need(len(fields)==3,'Malformed queue')
        if fields[0] in jobs or fields[1].split('_')[0] in jobs:own.append(line)
    return {'raw':raw,'scope_active':own,'unrelated_jobs_untouched':True}

def core_sources():
    p=BASE/'preparation/review.json';need(sha(p)==PREP,'Core preparation review changed');review=read(p)
    need(review['status']=='passed' and review['protocol_id']==PID and review['matrices_sha256']==MATRICES,'Core preparation identity')
    files=dict(review['files_sha256'])
    lock=read(REPO/'scripts/pi05/runtime_lock.json');files.update(lock['sdk_files'])
    for p,h in files.items():need(sha(p)==h,'Core/SDK source drift: '+p)
    for stage in MATRICES:matrix(stage)
    return files

def zero_start_gate():
    old=read(PREVIOUS/'pilot/receipt.json')
    need(sha(REPO/'.tmp/launcher-v1/launch.py')==old['source_sha256'],'Previous launcher source changed')
    need(old['job_id']=='212583' and old['indices']==list(range(6)) and old['source_sha256']=='34f52edb7bfc0b5bad04a7690cf7073cf3df45d3e7373bcbf4944a41b0b11882','Wrong prior startup identity')
    for p in [BASE/'pilot'/name for name in ('claims','attempts','evaluations')]+[PREVIOUS/'pilot/workers']:
        need(not p.exists(),'Prior core/worker evidence exists: cannot replace startup')
    a=accounting({'212583':list(range(6))});need(all(x=={'state':'FAILED','exit':'1:0'} for x in a['rows'].values()),'Prior startup not exactly FAILED1')
    q=owned_queue(['212583']);need(not q['scope_active'],'Prior startup still active')
    review=read(ZERO_REVIEW)
    need(review['status']=='zero_start_verified' and review['job_id']=='212583' and review['core_claims']==0 and review['effective_evaluations']==0,'Independent zero-start evidence required')
    for p,h in review['files_sha256'].items():need(sha(p)==h,'Independent zero-start evidence changed')
    return {'replacement':REPLACEMENT,'old_receipt_sha256':sha(PREVIOUS/'pilot/receipt.json'),'accounting':a,'queue':q,'absent_paths':[str(BASE/'pilot'/n) for n in ('claims','attempts','evaluations')]+[str(PREVIOUS/'pilot/workers')],'independent_review_sha256':sha(ZERO_REVIEW)}

def legacy_inventory():
    files=[F/'failed-stopped.json',R/'state.json',R/'capacity8/state.json',S/'state.json',S/'receipt.json',S/'partial-after-supplement-v1/independent-review.json']
    jobs={'169457':[0],'169476':list(range(1,234))}
    for batch in (1,2):
        p=R/f'batch-{batch}/receipt.json';d=read(p);files.append(p);jobs[d['job_id']]=d['indices']
    d=read(S/'receipt.json');jobs[d['job_id']]=d['indices'];need(sum(map(len,jobs.values()))==481,'Wrong historical formal scope')
    diagnostics=[('diagnostic-seed10036/receipt.json','job_id',[1]),('diagnostic-seed30022/capacity.json','diagnostic_job_id',[None]),('diagnostic-prefix38/capacity.json','diagnostic_job_id',[None]),('diagnostic-residency-ab/capacity.json','diagnostic_job_id',[None]),('diagnostic-subcall-211976_33/launch-v1/receipt.json','job_id',[None]),('diagnostic-subcall-211976_33-v2/launch-v2/receipt.json','job_id',[None])]
    for name,key,indices in diagnostics:
        p=R/name;files.append(p);jobs[str(read(p)[key])]=indices
    for name in ('cpu-readback-compat-v1','dynamic-readback-59-v1'):
        p=BASE.parent/'diagnostics'/name/'launch-v1/receipt.json';files.append(p);jobs[str(read(p)['job_id'])]=[None]
    for p in sorted((R/'capacity8').glob('[0-9]*/intent.json')):files += [p,p.parent/'result.json']
    need(len(jobs)==13 and sum(map(len,jobs.values()))==489,'Wrong original owned GPU scope')
    jobs['212583']=list(range(6))
    for name in ('profile.json','review.json','pilot/authorization.json','pilot/intent.json','pilot/response.json','pilot/receipt.json','pilot/state.json'):files.append(PREVIOUS/name)
    files += [PREVIOUS/'pilot'/f'slurm-212583_{i}.log' for i in range(6)]
    files += [REPO/'.tmp/launcher-v1/launch.py',ZERO_REVIEW,OUT/'startup-zero-evaluation.json',OUT/'scontrol-212583.txt']
    need(len(jobs)==14 and sum(map(len,jobs.values()))==495,'Wrong replacement history scope')
    return jobs,{str(p):sha(p) for p in files}

@contextmanager
def locks():
    OUT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for p in [*LOCKS,OUT/'scope.lock']:
            f=stack.enter_context(p.open('a+' if p.parent==OUT else 'r'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def validate_profile():
    p=read(OUT/'profile.json')
    need(p['source_sha256']==sha(__file__) and p['protocol_id']==PID and p['matrices_sha256']==MATRICES and p['preparation_review_sha256']==PREP,'Launcher profile changed')
    need(p['legacy_formal_tasks']==481 and p['legacy_diagnostics']==8 and p['max_submissions_per_cell']==1 and p['startup_replacement']==REPLACEMENT,'Budget changed')
    for f,h in p['legacy_files_sha256'].items():need(sha(f)==h,'Legacy evidence changed: '+f)
    need(core_sources()==p['core_files_sha256'],'Core manifest changed')
    return p

def auth(stage):
    p=validate_profile();d=OUT/stage;review=read(OUT/'review.json');a=read(d/'authorization.json')
    need(review['status']=='passed' and review['source_sha256']==sha(__file__) and review['profile_sha256']==sha(OUT/'profile.json'),'Independent launcher review required')
    need(a['status']=='authorized' and a['root_authorized'] is True and a['stage']==stage and a['protocol_id']==PID and a['matrix_sha256']==MATRICES[stage],'Explicit stage activation required')
    need(a['launcher_profile_sha256']==sha(OUT/'profile.json') and a['launcher_review_sha256']==sha(OUT/'review.json'),'Activation launcher binding')
    need(a['preparation_review']==str(BASE/'preparation/review.json') and a['preparation_review_sha256']==PREP,'Activation core review binding')
    if stage=='pilot':need(a['startup_replacement_authorized'] is True,'Explicit zero-evaluation replacement activation required')
    if stage=='formal':
        pilot=read(a['pilot_review']);need(sha(a['pilot_review'])==a['pilot_review_sha256'],'Pilot review changed')
        need(pilot['status']=='passed' and pilot['stage']=='pilot' and pilot['protocol_id']==PID and pilot['matrix_sha256']==MATRICES['pilot'] and pilot['episodes']==36 and pilot['cells']==6,'Full independently accepted pilot required')
        for name in ('routes','summary'):need(sha(BASE/'pilot'/f'{name}.json')==pilot[name+'_sha256'],'Pilot accepted output changed')
        prior=receipt('pilot');done=read(OUT/'pilot/complete.json')
        need(done['status']=='complete_pending_independent_review' and done['receipt_sha256']==sha(OUT/'pilot/receipt.json'),'Pilot collection incomplete')
        need(pilot['launcher_receipt_sha256']==sha(OUT/'pilot/receipt.json'),'Pilot review not bound to launcher receipt')
    return p,a

def gate(p,stage):
    if stage=='pilot':zero_start_gate()
    for f,h in p['legacy_files_sha256'].items():need(sha(f)==h,'Legacy evidence drift')
    need(read(R/'capacity8/state.json')['status']=='paused','Old capacity observer not paused')
    for path in (R/'capacity8').glob('[0-9]*/intent.json'):
        need(read(path.parent/'result.json')['receipt_sha256']==read(path)['receipt_sha256'],'Old capacity mutation pending')
    history=accounting(p['legacy_jobs']);q=owned_queue(p['legacy_jobs']);need(not q['scope_active'],'Old benchmark job active')
    other='formal' if stage=='pilot' else 'pilot';folder=OUT/other
    if (folder/'intent.json').exists():
        need((folder/'receipt.json').exists(),'Other stage submission uncertain');r=receipt(other)
        current=accounting({r['job_id']:r['indices']});need(not owned_queue([r['job_id']])['scope_active'],'Other stage still active')
        if stage=='pilot':raise ValueError('Pilot cannot follow a formal submission')
    nodes=query(['sinfo','-N','-h','-p','gpu','-o','%N|%T'])
    need({x.split('|')[0] for x in nodes.splitlines()}=={'node2','node3','node4','node5'},'Partition membership changed')
    return {'history':history,'queue':q,'partition':nodes,'time':time.time()}

def command(stage):
    m=matrix(stage);d=OUT/stage
    worker=['/usr/bin/python3',str(Path(__file__).resolve()),'worker','--stage',stage]
    return ['sbatch','--parsable','--partition=gpu','--exclude=node2,node3',f'--array=0-{len(m["cells"])-1}%4','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time='+m['resources']['wall_time'],'--no-requeue','--chdir='+str(REPO),'--job-name=sweep-readback-v2-'+stage,'--comment=readback-v2-'+sha(OUT/'profile.json'),'--output='+str(d/'slurm-%A_%a.log'),'--wrap=exec '+shlex.join(worker)]

def submit(stage,p,stopped):
    d=OUT/stage;need(not (d/'intent.json').exists() and not (d/'receipt.json').exists(),'Existing intent: never resubmit')
    live=gate(p,stage);need(not stopped(),'Paused before intent');argv=command(stage)
    save(d/'intent.json',{'stage':stage,'argv':argv,'matrix_sha256':MATRICES[stage],'profile_sha256':sha(OUT/'profile.json'),'review_sha256':sha(OUT/'review.json'),'authorization_sha256':sha(d/'authorization.json'),'source_sha256':sha(__file__),'gate':live,'time':time.time()})
    need(not stopped(),'Paused after intent: manual reconciliation only')
    try:response=subprocess.run(argv,text=True,capture_output=True,timeout=120)
    except BaseException as exc:save(d/'submission-unknown.json',{'type':type(exc).__name__,'no_retry':True});raise
    save(d/'response.json',{'returncode':response.returncode,'stdout':response.stdout,'stderr':response.stderr})
    need(response.returncode==0 and response.stdout.strip().isdecimal(),'Uncertain submission: never resubmit')
    r={'stage':stage,'job_id':response.stdout.strip(),'indices':list(range(len(matrix(stage)['cells']))),'intent_sha256':sha(d/'intent.json'),'response_sha256':sha(d/'response.json'),'authorization_sha256':sha(d/'authorization.json'),'profile_sha256':sha(OUT/'profile.json'),'source_sha256':sha(__file__),'time':time.time()}
    save(d/'receipt.json',r);return r

def receipt(stage):
    d=OUT/stage;r=read(d/'receipt.json');i=read(d/'intent.json');res=read(d/'response.json')
    need(r['stage']==stage and str(r['job_id']).isdigit() and r['indices']==list(range(len(matrix(stage)['cells']))),'Wrong receipt scope')
    for key,path in [('intent_sha256',d/'intent.json'),('response_sha256',d/'response.json'),('authorization_sha256',d/'authorization.json'),('profile_sha256',OUT/'profile.json')]:need(r[key]==sha(path),'Receipt binding changed')
    need(r['source_sha256']==sha(__file__) and i['source_sha256']==sha(__file__) and i['argv']==command(stage),'Launcher/command drift')
    need(i['authorization_sha256']==r['authorization_sha256'] and i['profile_sha256']==r['profile_sha256'] and i['review_sha256']==sha(OUT/'review.json') and i['matrix_sha256']==MATRICES[stage],'Intent identity drift')
    need(res['returncode']==0 and res['stdout'].strip()==r['job_id'],'Invalid receipt response');return r

def fields(line):return {k:v.strip() for k,v in re.findall(r'([A-Za-z][A-Za-z0-9_/:]*)=(.*?)(?=\s+[A-Za-z][A-Za-z0-9_/:]*=|$)',line)}
def indices(value):
    value=value.split('%')[0];out=[]
    for part in value.split(','):
        need(bool(re.fullmatch(r'\d+(?:-\d+)?',part)),'Truncated array display')
        ends=list(map(int,part.split('-')));out.extend(range(ends[0],ends[-1]+1))
    need(len(out)==len(set(out)),'Duplicate array indices');return set(out)
def resources(raw,r,stage,worker_index=None,partial=False):
    m=matrix(stage);seen=set();rows=[]
    for line in raw.splitlines():
        if not line.strip():continue
        v=fields(line);rows.append(v)
        fixed={'ArrayJobId':r['job_id'],'ArrayTaskThrottle':'4','Partition':'gpu','ExcNodeList':'node[2-3]','NumCPUs':'8','CPUs/Task':'8','NumNodes':'1','MinMemoryNode':'64G','TimeLimit':m['resources']['wall_time'],'Requeue':'0','Restarts':'0','WorkDir':str(REPO),'Comment':'readback-v2-'+sha(OUT/'profile.json')}
        for k,value in fixed.items():need(v.get(k)==value,'Slurm resource/identity mismatch: '+k)
        need(v.get('UserId')=='jianzhongchen(2020)' and v.get('TresPerNode')=='gres/gpu:1','Wrong owner/GPU allocation')
        ix=indices(v['ArrayTaskId']);need(ix.issubset(r['indices']) and not seen.intersection(ix),'Wrong/duplicate task set');seen.update(ix)
        node=v.get('NodeList');pending=v.get('JobState') in ('PENDING','CONFIGURING')
        need(node in ('node4','node5') or (pending and node in ('','(null)')),'Unexpected assigned node')
    need(rows,'Empty scontrol readback')
    if worker_index is None and not partial:need(seen==set(r['indices']),'Incomplete resource readback')
    elif worker_index is not None:need(seen=={worker_index},'Wrong worker resource record')
    return rows

def core_command(stage,action,job=None):
    lock=read(REPO/'scripts/pi05/runtime_lock.json');argv=[str(Path(lock['sim_prefix'])/'bin/python'),str(REPO/'scripts/pi05/matrix_v2.py'),action,'--matrix',str(BASE/'contracts'/f'{stage}.json'),'--digest',MATRICES[stage]]
    if action=='run':argv+=['--authorization',str(OUT/stage/'authorization.json'),'--authorization-sha',sha(OUT/stage/'authorization.json')]
    else:argv+=['--job',job]
    return argv

def clean_env():
    env=dict(os.environ);env.pop('PYTHONHASHSEED',None);env['PYTHONDONTWRITEBYTECODE']='1'
    env['PYTHONPATH']=os.pathsep.join(map(str,[REPO,REPO/'scripts/pi05',REPO/'external/openpi/src',REPO/'external/openpi/packages/openpi-client/src']))
    return env

def worker_identity(stage,r,env):
    need(env.get('SLURM_ARRAY_JOB_ID')==r['job_id'] and env.get('SLURM_ARRAY_TASK_ID','').isdigit(),'Wrong array identity')
    i=int(env['SLURM_ARRAY_TASK_ID']);need(i in r['indices'],'Wrong index')
    need(env.get('SLURMD_NODENAME') in ('node4','node5') and env.get('SLURM_RESTART_COUNT','0')=='0','Wrong node/restarted task')
    return i

def worker(stage):
    deadline=time.monotonic()+180
    while not (OUT/stage/'receipt.json').exists() and time.monotonic()<deadline:time.sleep(.2)
    auth(stage);r=receipt(stage);i=worker_identity(stage,r,os.environ)
    raw=query(['scontrol','show','job','-o',f'{r["job_id"]}_{i}']);rows=resources(raw,r,stage,i)
    save(OUT/stage/'workers'/f'{r["job_id"]}_{i}.json',{'receipt_sha256':sha(OUT/stage/'receipt.json'),'authorization_sha256':r['authorization_sha256'],'matrix_sha256':MATRICES[stage],'job_id':r['job_id'],'index':i,'restarts':0,'resource_readback':raw,'source_sha256':sha(__file__),'time':time.time()})
    argv=core_command(stage,'run');os.execve(argv[0],argv,clean_env())

def worker_proof(stage,r,i):
    d=OUT/stage;p=d/'workers'/f'{r["job_id"]}_{i}.json';v=read(p)
    need(v['receipt_sha256']==sha(d/'receipt.json') and v['index']==i and v['job_id']==r['job_id'] and v['restarts']==0,'Worker proof identity drift')
    need(v['source_sha256']==sha(__file__) and v['matrix_sha256']==MATRICES[stage] and v['authorization_sha256']==r['authorization_sha256'],'Worker proof source/activation drift')
    resources(v['resource_readback'],r,stage,i)
    return str(p),sha(p)

def resource_snapshot(stage,r,account):
    # scontrol is a live cache. Expired terminal records are proven by each worker's
    # immutable pre-core readback, never by guessing resource defaults.
    terminal=all(v['state'] in TERMINAL for v in account['rows'].values())
    try:raw=query(['scontrol','show','job','-o',r['job_id']])
    except subprocess.CalledProcessError:
        if not terminal:raise
        raw=''
    rows=resources(raw,r,stage,partial=True) if raw.strip() else []
    seen=set().union(*(indices(v['ArrayTaskId']) for v in rows)) if rows else set()
    proofs={};failed_without_worker=[]
    for i in set(r['indices'])-seen:
        a=account['rows'][f'{r["job_id"]}_{i}'];need(a['state'] in TERMINAL,'Active task missing resource record')
        p=OUT/stage/'workers'/f'{r["job_id"]}_{i}.json'
        if p.exists():key,value=worker_proof(stage,r,i);proofs[key]=value
        else:
            need(a!={'state':'COMPLETED','exit':'0:0'},'Successful task missing worker resource proof')
            failed_without_worker.append(i)
    return {'raw':raw,'rows':rows,'worker_proofs_sha256':proofs,'failed_without_worker':sorted(failed_without_worker),'accounting':account,'receipt_sha256':sha(OUT/stage/'receipt.json'),'time':time.time()}

def follow(stage,r,stopped):
    d=OUT/stage;delay=30
    while not stopped():
        try:
            receipt(stage);account=accounting({r['job_id']:r['indices']},False);queue=owned_queue([r['job_id']])
            if not (d/'resource-readback.json').exists():save(d/'resource-readback.json',resource_snapshot(stage,r,account))
            delay=30
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired,IncompleteAccounting):
            state(stage,{'status':'waiting_accounting','receipt_sha256':sha(d/'receipt.json'),'time':time.time()})
            end=time.monotonic()+delay
            while not stopped() and time.monotonic()<end:time.sleep(.5)
            delay=min(120,delay*2);continue
        state(stage,{'status':'following','receipt_sha256':sha(d/'receipt.json'),'accounting':account,'queue':queue,'time':time.time()})
        if all(x['state'] in TERMINAL for x in account['rows'].values()) and not queue['scope_active']:
            if not (d/'terminal.json').exists():save(d/'terminal.json',{'accounting':account,'queue':queue,'receipt_sha256':sha(d/'receipt.json'),'time':time.time()})
            old=read(d/'terminal.json');need(old['receipt_sha256']==sha(d/'receipt.json') and old['accounting']['rows']==account['rows'] and not old['queue']['scope_active'],'Saved terminal evidence drift')
            if not all(x=={'state':'COMPLETED','exit':'0:0'} for x in account['rows'].values()):
                state(stage,{'status':'needs_attention','no_retry':True,'receipt_sha256':sha(d/'receipt.json'),'terminal_sha256':sha(d/'terminal.json')});return
            # Recheck every external wrapper proof and the core's exclusive claim before collection.
            proofs={}
            for i in r['indices']:
                path,digest=worker_proof(stage,r,i);proofs[path]=digest;claim=read(BASE/stage/'claims'/f'{i}.json')
                need(claim['job']==f'{r["job_id"]}_{i}' and claim['authorization_sha256']==r['authorization_sha256'],'Claim/receipt mismatch')
            if stopped():break
            subprocess.run(core_command(stage,'collect',r['job_id']),cwd=REPO,env=clean_env(),check=True)
            value={'status':'complete_pending_independent_review','receipt_sha256':sha(d/'receipt.json'),'matrix_sha256':MATRICES[stage],'routes_sha256':sha(BASE/stage/'routes.json'),'summary_sha256':sha(BASE/stage/'summary.json'),'terminal_sha256':sha(d/'terminal.json'),'automatic_next_stage':False,'worker_proofs_sha256':proofs,'resource_readback_sha256':sha(d/'resource-readback.json')}
            if (d/'complete.json').exists():need(read(d/'complete.json')==value,'Completion drift')
            else:save(d/'complete.json',value)
            state(stage,value);return
        end=time.monotonic()+30
        while not stopped() and time.monotonic()<end:time.sleep(.5)
    state(stage,{'status':'paused','receipt_sha256':sha(d/'receipt.json'),'submitted_jobs_preserved':True})

def prepare():
    with locks():
        core=core_sources();zero=zero_start_gate();save(OUT/'startup-zero-evaluation.json',zero);jobs,files=legacy_inventory()
        p={'schema':1,'source_sha256':sha(__file__),'protocol_id':PID,'matrices_sha256':MATRICES,'preparation_review_sha256':PREP,'core_files_sha256':core,'legacy_jobs':jobs,'legacy_files_sha256':files,'legacy_formal_tasks':481,'legacy_diagnostics':8,'max_submissions_per_cell':1,'automatic_retry':False,'automatic_stage_transition':False,'startup_replacement':REPLACEMENT,'prior_launcher_preserved':str(PREVIOUS)}
        live=gate(p,'pilot');save(OUT/'profile.json',p);save(OUT/'preparation-gate.json',live)

def dispatch(stage,mode):
    stopped={'value':False}
    def mark(*args):stopped['value']=True
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,mark)
    with locks():
        d=OUT/stage;d.mkdir(exist_ok=True)
        try:
            p,a=auth(stage)
            if mode=='launch':r=submit(stage,p,lambda:stopped['value'])
            else:r=receipt(stage)
            follow(stage,r,lambda:stopped['value'])
        except BaseException as exc:
            state(stage,{'status':'paused' if stopped['value'] else 'needs_attention','error':str(exc),'no_retry':True,'submitted_jobs_preserved':True});raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','check','launch','follow','worker']);parser.add_argument('--stage',choices=['pilot','formal'],default='pilot');args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='check':
        with locks():print(json.dumps(gate(validate_profile(),args.stage),indent=2))
    elif args.action=='worker':worker(args.stage)
    else:dispatch(args.stage,args.action)
