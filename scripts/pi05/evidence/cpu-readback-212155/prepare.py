"""CPU-only freeze. No simulator import, GPU initialization or scheduling."""
import importlib.metadata
import json
from pathlib import Path
import sys
import runner as r

def prepare():
    sys.path.insert(0,str(r.REPO/'scripts/pi05'));from protocol import identity
    protocol=identity();sources={str(r.REPO/k):v for k,v in protocol['files'].items()}
    packages=r.REPO/'.venv/lib/python3.12/site-packages'
    for rel in ['mani_skill/utils/structs/render_camera.py','mani_skill/sensors/camera.py','mani_skill/utils/common.py',
                'mani_skill/render/shaders.py','mani_skill/envs/sapien_env.py','mani_skill/envs/scene.py','mani_skill/envs/utils/system/backend.py']:
        sources[str(packages/rel)]=r.sha(packages/rel)
    native=list((packages/'sapien').glob('pysapien*.so'));r.require(sorted(p.name.split('.')[0] for p in native)==['pysapien','pysapien_pinocchio'],'Unexpected SAPIEN native library layout')
    for p in native:sources[str(p)]=r.sha(p)
    for name in ['scripts/pi05/recovery_monitor.py','scripts/pi05/queue_train.py']:sources[str(r.REPO/name)]=r.sha(r.REPO/name)
    original=Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/evaluations/211976_33-async-e10-s30000-v0.125/episodes/workers/episode_0028')
    artifacts={str(original/'initial-states.jsonl'):r.sha(original/'initial-states.jsonl')}
    r.require(r.sha(r.HERE/'fixture/initial-states.jsonl')==artifacts[str(original/'initial-states.jsonl')],'Initial fixture drift')
    for view in ['fixed_cam','wrist_cam']:
        p=original/'initial-images'/f'30028-{view}.png';artifacts[str(p)]=r.sha(p)
        r.require(r.sha(r.HERE/'fixture'/p.name)==r.sha(p),'Image fixture drift')
    ref=r.read(r.HERE/'fixture/initial-states.jsonl');cams=ref['state']['render_identity']['cameras']
    textures={k:['Color','PositionSegmentation' if k=='hand_camera' else 'Position'] for k in cams}
    r.require(set(cams)=={'hand_camera','head_camera','side_camera_minus_y','side_camera_plus_y','wrist_camera'},'Unexpected camera set')
    files=['readback.py','runner.py','prepare.py','test_readback.py','test_runner.py','fixture/initial-states.jsonl','fixture/30028-fixed_cam.png','fixture/30028-wrist_cam.png']
    m={'schema':1,'diagnostic_only':True,'scope':'one_reset_frame_all_five_cameras_no_actions','seed':30028,'speed':.125,
       'formal_protocol':protocol,'source_files':sources,'bundle_files':{k:r.sha(r.HERE/k) for k in files},'original_artifacts':artifacts,
       'versions':{k:importlib.metadata.version(k) for k in ['sapien','mani_skill','torch','numpy']},'camera_identity':cams,'expected_textures':textures,
       'observation_flags':{'rgb':True,'depth':True,'position':False,'segmentation':False,'normal':False,'albedo':False},
       'candidate_transport':'cpu_staging_immediate_owned_C_copy_dtype_preserved_sync_to_original_render_cuda',
       'formal_protocol_changed':False,'gpu_validation_done':False,'limits':'Compatibility only; not native repair or formal evaluation; future adoption requires explicit new protocol identity.'}
    r.write(r.HERE/'manifest.json',m);print(json.dumps({'manifest_sha256':r.sha(r.HERE/'manifest.json'),'source_files':len(sources),'bundle_files':len(files)},indent=2))
if __name__=='__main__':prepare()
