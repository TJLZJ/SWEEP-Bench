"""Content identity for SWEEP evaluation implementation and native task sources."""
import hashlib
import json
import subprocess
from pathlib import Path


def identity():
    root=Path(__file__).resolve().parents[2]
    names=('evaluate_isolated.py','evaluate.py','evaluate.sbatch','evaluate_matrix.sbatch','protocol.py','schedule.py','actions.py','rtc.py',
           'pairing.py','render_identity.py','summarize.py','policy_server.py','sweep_config.py','checkpoint_manifest.py','run_python.sh',
           'cpu_readback.py','transport_v2.py','source_guard.py','runtime_lock.json','matrix_v2.py',
           'recovery_monitor.py','recovery_diagnostics/sitecustomize.py','queue_train.py','provenance.py')
    paths=[root/'scripts/pi05'/name for name in names]
    paths+=sorted(p for p in (root/'sweep_bench').rglob('*') if p.suffix in ('.py','.json','.yaml','.yml','.toml') and p.is_file())
    paths += [root/name for name in ('pyproject.toml','uv.lock') if (root/name).exists()]
    dependency=root/'external/openpi'
    revision=subprocess.check_output(['git','-C',str(dependency),'rev-parse','HEAD'],text=True).strip()
    assert revision=='d711565315886bb571dfcb12a1288a99cfee1857'
    for args in (['diff','--quiet'],['diff','--cached','--quiet']):subprocess.run(['git','-C',str(dependency),*args],check=True)
    files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    from pairing import PAIRING_RULE
    constants={'initial_comparability':PAIRING_RULE,'native_hz':20,'delay_steps':2,'horizon':10,'action':'absolute_joint7_gripper01',
               'platform_style':'box','early_fail':True,'all_domain_randomization':True,
               'episode_seed_strategy':'fresh_process_per_episode_seed_plus_index','timing':'controlled_steps_v1'}
    from source_guard import verify_sdk,read_lock
    sdk=verify_sdk();lock=read_lock()
    constants['observation_transport']='cpu_owned_to_original_render_cuda_v1'
    constants['hashseed_policy']=lock['hashseed_policy']
    payload={'schema':3,'parent_protocol_id':lock['original_protocol_id'],'openpi_commit':revision,'files':files,'constants':constants,'sdk_native_files':sdk,'sim_versions':lock['sim_versions']}
    return {**payload,'protocol_id':hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()}
