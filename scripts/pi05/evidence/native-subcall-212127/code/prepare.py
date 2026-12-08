"""CPU-only seal of the fixed 211976_33 diagnostic. Never launches anything."""
import json
from pathlib import Path
import sys
import runner as r


def prepare():
    sys.path.insert(0,str(r.REPO/'scripts/pi05'))
    from protocol import identity
    original=r.read(r.HERE/'failure-211976_33/formal-contract.json')
    current=identity();r.require(current==original['evaluation']['protocol'],'Current formal protocol drift')
    trace=[json.loads(x) for x in (r.HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()]
    prefix=r.reconstruct(trace)
    source={str(r.REPO/name):digest for name,digest in current['files'].items()}
    extras=['scripts/pi05/recovery_monitor.py','scripts/pi05/queue_train.py',
       '.venv/lib/python3.12/site-packages/mani_skill/envs/sapien_env.py',
       '.venv/lib/python3.12/site-packages/mani_skill/envs/scene.py']
    for rel in extras:source[str(r.REPO/rel)]=r.sha(r.REPO/rel)
    for target in r.read(r.HERE/'target-contract.json')['targets']:
        r.require(r.sha(target['file'])==target['file_sha256'],'Target drift')
        source[target['file']]=target['file_sha256']
    worker=Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/evaluations/211976_33-async-e10-s30000-v0.125/episodes/workers/episode_0028')
    root=Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343')
    fixtures=['trace.jsonl','initial-states.jsonl','initial-images/30028-fixed_cam.png','initial-images/30028-wrist_cam.png']
    artifacts={str(worker/name):r.sha(worker/name) for name in fixtures}
    for name in fixtures:r.require(r.sha(r.HERE/'failure-211976_33'/name)==artifacts[str(worker/name)],'Copied fixture differs')
    for local,remote in [('formal-contract.json',root/'contract.json'),('started.json',root/'recovery-v1/attempts/211976_33/started.json'),
                         ('exit.json',root/'recovery-v1/attempts/211976_33/exit.json'),('python-stack.log',root/'recovery-v1/attempts/211976_33/diagnostics/3099999.stack.log')]:
        artifacts[str(remote)]=r.sha(remote);r.require(r.sha(r.HERE/'failure-211976_33'/local)==r.sha(remote),'Audit copy differs')
        fixtures.append(local)
    bundle=['runner.py','probe.py','test_probe.py','test_runner.py','test_nullable_requests.py','test_worker_path.py','target-contract.json','prepare.py']+['failure-211976_33/'+x for x in fixtures]
    result={'schema':1,'diagnostic_only':True,'target':{'attempt':'211976_33','seed':30028,'step':59,'mode':'async','execute':10,'speed':.125},
        'repo':str(r.REPO),'protocol':current,'source_files':source,'bundle_files':{x:r.sha(r.HERE/x) for x in bundle},
        'original_artifacts':artifacts,'prefix':prefix,
        'original_request_rgb_coverage':{'known_request_ids':[0],'unknown_request_ids':[1,2,3,4,5],'all_original_requests_verifiable':False},
        'version':2,'prior_diagnostic_job':'212084','prior_diagnostic_failure':'runner treated normal nullable RGB hash as dict; not native reproduction',
        'evidence':{'completed_actions':58,'requests':6,'last_request_id':5,'last_request_observation_step':50,
            'unreturned_action_is_chunk_index':8,'initial_state_sha256':r.read(r.HERE/'failure-211976_33/initial-states.jsonl')['initial_state_sha256'],
            'original_gpu_uuid':r.read(r.HERE/'failure-211976_33/started.json')['uuid']},
        'limits':{'original_hash_order_unknown':True,'policy_input_history_not_replayed':True,'no_policy_residency':True,
            'marker_timing_perturbed':True,'no_gpu_execution_yet':True,'not_a_formal_result':True,
            'startup_seconds':1800,'stall_seconds':300,'arm_wall_seconds':2400,'native_capture_seconds':20}}
    r.write(r.HERE/'runner-manifest.json',result)
    print(json.dumps({'manifest_sha256':r.sha(r.HERE/'runner-manifest.json'),'runner_sha256':r.sha(r.HERE/'runner.py'),
        'step59':prefix[-1],'source_files':len(source),'original_artifacts':len(artifacts)},indent=2))

if __name__=='__main__':prepare()
