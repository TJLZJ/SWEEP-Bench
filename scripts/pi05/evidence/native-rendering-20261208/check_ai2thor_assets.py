"""Read-only CPU audit of the exact referenced scene/glTF data; no simulator imports."""
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import numpy as np

ROOT = Path('/shared/public/jianzhongchen/SWEEP-Bench/assets/maniskill/data/scene_datasets/ai2thor')
META = Path.home() / 'Projects/SWEEP-Bench/.venv/lib/python3.12/site-packages/mani_skill/utils/scene_builder/ai2thor/metadata/ArchitecTHOR.json'
OUT = Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343/recovery-v1/asset-static-audit-028.json')
issues = []
inventory = {}


def read(path):
    data = path.read_bytes()
    inventory[str(path)] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
    return data


def finite_json(value, path):
    if isinstance(value, float) and not math.isfinite(value):
        issues.append({'path': str(path), 'issue': 'nonfinite JSON number'})
    elif isinstance(value, dict):
        for v in value.values():finite_json(v, path)
    elif isinstance(value, list):
        for v in value:finite_json(v, path)


def json_file(path):
    value = json.loads(read(path));finite_json(value, path);return value


def glb(path):
    data = read(path);magic, version, length = struct.unpack_from('<4sII', data)
    assert magic == b'glTF' and version == 2 and length == len(data)
    offset = 12;chunks = []
    while offset < length:
        size, kind = struct.unpack_from('<I4s', data, offset);offset += 8
        assert offset + size <= length
        chunks.append((kind, data[offset:offset+size]));offset += size
    assert offset == length and chunks[0][0] == b'JSON'
    value = json.loads(chunks[0][1]);finite_json(value, path)
    binary = [b for kind,b in chunks if kind == b'BIN\0']
    buffers = []
    for b in value.get('buffers', []):
        if 'uri' in b:
            assert not b['uri'].startswith(('data:', 'http:','https:')), 'Unsupported embedded/external URI'
            buffer = read(path.parent / b['uri'])
        else:
            assert len(binary) == 1;buffer = binary[0]
        assert len(buffer) >= b['byteLength'];buffers.append(buffer)
    views = value.get('bufferViews', [])
    for v in views:
        assert v.get('byteOffset',0) + v['byteLength'] <= len(buffers[v['buffer']])
    dtype = {5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
    width = {'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT2':4,'MAT3':9,'MAT4':16}
    arrays = [];float_count = 0
    for a in value.get('accessors', []):
        assert 'sparse' not in a and 'bufferView' in a, 'Unsupported sparse/non-buffer accessor'
        v = views[a['bufferView']];d = np.dtype(dtype[a['componentType']]);n = width[a['type']]
        stride = v.get('byteStride', d.itemsize*n);count = a['count'];start = a.get('byteOffset',0)
        assert count > 0 and stride >= d.itemsize*n
        assert start + (count-1)*stride + n*d.itemsize <= v['byteLength']
        arr = np.ndarray((count,n),dtype=d,buffer=buffers[v['buffer']],
            offset=v.get('byteOffset',0)+start,strides=(stride,d.itemsize))
        assert np.isfinite(arr).all(), 'Nonfinite accessor payload'
        if a['componentType']==5126:float_count += arr.size
        arrays.append(arr)
    triangles = 0;vertices = 0;position_max = 0.;quat_error = 0.
    for mesh in value.get('meshes', []):
        for primitive in mesh['primitives']:
            assert 'KHR_draco_mesh_compression' not in primitive.get('extensions',{}), 'Unsupported compressed primitive'
            pos = arrays[primitive['attributes']['POSITION']];vertices += len(pos)
            position_max = max(position_max,float(np.abs(pos).max()))
            if 'indices' in primitive:
                indices = arrays[primitive['indices']];assert int(indices.max()) < len(pos)
                length = indices.size
            else:length = len(pos)
            if primitive.get('mode',4)==4:triangles += length//3
    for node in value.get('nodes', []):
        if 'rotation' in node:quat_error = max(quat_error,abs(float(np.linalg.norm(node['rotation']))-1))
        if 'scale' in node and any(x==0 for x in node['scale']):issues.append({'path':str(path),'issue':'zero node scale'})
    for img in value.get('images', []):
        if 'uri' in img:
            assert not img['uri'].startswith(('data:', 'http:','https:')), 'Unsupported image URI'
            read(path.parent / img['uri'])
        else:assert img['bufferView'] < len(views)
    transparent = sum(m.get('pbrMetallicRoughness',{}).get('baseColorFactor',[1,1,1,1])[3]==0
                      for m in value.get('materials', []))
    return {'vertices':vertices,'triangles':triangles,'float_values_checked':float_count,
        'position_max_abs':position_max,'node_quaternion_max_norm_error':quat_error,
        'zero_alpha_materials':transparent,'extensions_used':value.get('extensionsUsed',[])}


meta = json_file(META);scenes = [];assets = set()
for index in (0,2,8):
    path = ROOT/'ai2thor-hab/configs/scenes/ArchitecTHOR'/meta['scenes'][index]
    scene = json_file(path);refs = [ROOT/'ai2thor-hab/assets'/(scene['stage_instance']['template_name']+'.glb')]
    error = 0.;translation = 0.
    for obj in scene['object_instances']:
        refs.append(ROOT/'ai2thorhab-uncompressed/assets'/(obj['template_name']+'.glb'))
        json_file(ROOT/'ai2thorhab-uncompressed/configs'/(obj['template_name']+'.object_config.json'))
        error = max(error,abs(float(np.linalg.norm(obj['rotation']))-1))
        translation = max(translation,max(abs(x) for x in obj['translation']))
        assert all(math.isfinite(x) for x in obj['translation']+obj['rotation']+obj['non_uniform_scale'])
    assets.update(refs)
    scenes.append({'index':index,'path':str(path),'objects':len(scene['object_instances']),
        'quaternion_max_norm_error':error,'translation_max_abs':translation,'mesh_paths':list(map(str,sorted(set(refs))))})
meshes = {}
for path in sorted(assets):
    try:meshes[str(path)] = glb(path)
    except Exception as exc:issues.append({'path':str(path),'issue':repr(exc)})
for scene in scenes:
    selected = [meshes[p] for p in scene['mesh_paths'] if p in meshes]
    scene['unique_asset_triangles'] = sum(x['triangles'] for x in selected)
    scene['zero_alpha_materials'] = sum(x['zero_alpha_materials'] for x in selected)
value = {'time':time.time(),'audit_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'scenes':scenes,'mesh_count':len(assets),'parsed_mesh_count':len(meshes),'meshes':meshes,'issues':issues,
    'files':inventory,'float_values_checked':sum(x['float_values_checked'] for x in meshes.values()),
    'limitations':['Local reference/GLB structural checks and numeric finite checks only; no authoritative upstream checksum comparison.',
        'No renderer, simulator, GPU, texture decoding, BVH construction, or runtime physics was exercised.',
        'Sparse/compressed or unsupported layouts are reported as issues rather than declared valid.',
        'Opacity-zero materials can explain existing import warnings but do not establish DeviceLost causality.']}
with OUT.open('x') as stream:json.dump(value,stream,indent=2)
print(json.dumps({'output':str(OUT),'mesh_count':len(assets),'parsed_mesh_count':len(meshes),
    'float_values_checked':value['float_values_checked'],'issues':issues[:15],
    'scenes':[{k:v for k,v in x.items() if k!='mesh_paths'} for x in scenes]},indent=2))
