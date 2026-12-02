"""Content identity for SWEEP evaluation implementation and native task sources."""
import hashlib
import json
import subprocess
from pathlib import Path


def identity():
    root=Path(__file__).resolve().parents[2]
    names=('evaluate_isolated.py','evaluate.py','evaluate.sbatch','evaluate_matrix.sbatch','protocol.py','schedule.py','actions.py','rtc.py',
           'pairing.py','render_identity.py','summarize.py','policy_server.py','sweep_config.py','checkpoint_manifest.py','run_python.sh')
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
    payload={'schema':2,'openpi_commit':revision,'files':files,'constants':constants}
    return {**payload,'protocol_id':hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()}
