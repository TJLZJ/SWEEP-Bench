"""Frozen initial-state comparability gates, with bounded native RGB roundoff."""
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image

PAIRING_RULE={'schema':'strict_scene_bounded_rgb_v2','shape':[224,224,3],
              'max_abs':4,'mean_abs':0.001,'changed_pixel_fraction':0.001}
VIEWS=('fixed_cam','wrist_cam')


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def pixel_metrics(a,b):
    assert a.dtype==b.dtype==np.uint8 and a.shape==b.shape==(224,224,3)
    delta=np.abs(a.astype(np.int16)-b.astype(np.int16))
    count=int(np.any(delta!=0,axis=-1).sum());total=int(delta.sum())
    result={'max_abs':int(delta.max()),'mean_abs':total/delta.size,'sum_abs':total,
            'changed_pixels':count,'changed_pixel_fraction':count/(224*224)}
    assert result['max_abs']<=PAIRING_RULE['max_abs'],result
    assert result['mean_abs']<=PAIRING_RULE['mean_abs'],result
    assert result['changed_pixel_fraction']<=PAIRING_RULE['changed_pixel_fraction'],result
    return result


def load_png(path,expected_sha):
    with Path(path).open('rb') as stream:header=stream.read(29)
    assert header[:8]==b'\x89PNG\r\n\x1a\n' and header[12:16]==b'IHDR'
    assert header[24:26]==bytes((8,2)),'Expected native 8-bit RGB PNG, without decoder downconversion'
    with Image.open(path) as image:
        assert image.format=='PNG' and image.mode=='RGB' and image.size==(224,224),'Expected unmodified lossless RGB PNG'
        image.load();array=np.array(image)
    assert array.dtype==np.uint8 and array.shape==(224,224,3)
    assert hashlib.sha256(array.tobytes()).hexdigest()==expected_sha,'PNG content differs from recorded input'
    return array


def load_cell(path,value,stats):
    root=Path(path).parent;episodes=value['episodes']
    records=[json.loads(line) for line in (root/'initial-states.jsonl').read_text().splitlines()]
    assert 'initial_inputs' in stats,'Missing actual policy input identities'
    requests=stats['initial_inputs']
    assert len(records)==len(requests)==len(episodes)
    assert len(list((root/'initial-images').glob('*.png')))==2*len(episodes)
    result=[]
    for ep,record,request in zip(episodes,records,requests):
        seed=ep['episode_seed'];state=record['state']
        assert record['episode_seed']==request['episode_id']==seed and request['observation_step']==0
        assert digest(state)==record['initial_state_sha256']==ep['initial_state_sha256']
        hashes=state['initial_images_sha256'];assert set(hashes)==set(VIEWS)
        assert request['image_sha256']==hashes,'Actual policy input differs from saved initial image'
        strict={k:v for k,v in state.items() if k!='initial_images_sha256'}
        assert set(strict)=={'official_provenance','physics','prompt','background','belt_velocity','render_identity'}
        render=strict['render_identity']
        assert set(render)=={'sensor_param','cameras','scenes','global_renderer'}
        assert render['sensor_param'] and render['cameras'] and render['scenes']
        assert set(render['global_renderer'])=={'shader_pack','msaa','camera_shader_dir'}
        images={k:root/'initial-images'/f'{seed}-{k}.png' for k in VIEWS}
        for k in VIEWS:load_png(images[k],hashes[k])
        # Keep content identities/paths, not all formal RGB arrays or large scene dictionaries.
        result.append({'seed':seed,'strict':digest(strict),'images':images,'image_hashes':hashes,
                       'total_sha256':ep['initial_state_sha256']})
    return result


def compare_group(records,require_six=False):
    if require_six:assert len(records)==6
    output=[]
    # At most six conditions (12 images) are resident for a paired initial state.
    decoded={name:{k:(v if isinstance(v,np.ndarray) else load_png(v,row['image_hashes'][k]))
        for k,v in row['images'].items()} for name,row in records}
    assert len(decoded)==len(records),'Duplicate pairing condition'
    for (name,a),(other,b) in combinations(records,2):
        assert a['strict']==b['strict'],f'Strict scene/camera/material mismatch: {name}, {other}'
        output.append({'left':name,'right':other,'total_sha256_equal':a['total_sha256']==b['total_sha256'],
            'views':{k:pixel_metrics(decoded[name][k],decoded[other][k]) for k in VIEWS}})
    return output
