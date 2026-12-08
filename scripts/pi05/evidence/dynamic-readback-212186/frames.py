"""Complete, typed physics and already-returned five-camera RGBD snapshots.

Never calls capture/get_obs/env.step. Any tensor CPU copy adds synchronization;
these records are diagnostic sampling, not original wall-timing measurements.
"""
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np
import readback

require=readback.require

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,sort_keys=True,indent=2,allow_nan=False)

def safe_values(value):
    if isinstance(value,list):return [safe_values(x) for x in value]
    if isinstance(value,float) and not math.isfinite(value):
        return {'nonfinite':'nan' if math.isnan(value) else 'positive_inf' if value>0 else 'negative_inf','float64_bits':struct.pack('>d',value).hex()}
    return value

def array_key(path):return 'a_'+hashlib.sha256(json.dumps(path,ensure_ascii=True).encode()).hexdigest()

def array_record(arr):
    require(isinstance(arr,np.ndarray) and arr.dtype.kind in 'buif' and arr.dtype.isnative,'Unsupported numeric array')
    own=np.array(arr,copy=True,order='C',subok=False)
    masks={}
    if arr.dtype.kind=='f':
        for name,fn in [('nan',np.isnan),('positive_inf',np.isposinf),('negative_inf',np.isneginf)]:
            mask=fn(own);masks[name]={'count':int(mask.sum()),'mask_sha256':hashlib.sha256(mask.tobytes()).hexdigest()}
    return {'metadata':{'shape':list(arr.shape),'dtype':arr.dtype.str,'strides_bytes':list(arr.strides),'device':'cpu','layout':'numpy'},
            'nonfinite':masks,'data_sha256':hashlib.sha256(own.tobytes(order='C')).hexdigest()},own

def typed_state(value,arrays,path=()):
    import torch
    if isinstance(value,torch.Tensor):
        rec,own=readback.tensor_record(value);kind='torch.Tensor'
    elif isinstance(value,np.ndarray):rec,own=array_record(value);kind='numpy.ndarray'
    elif isinstance(value,np.generic):rec,own=array_record(np.asarray(value));kind='numpy.scalar'
    else:
        if isinstance(value,dict):
            require(all(isinstance(k,str) for k in value),'Physics mapping must have string keys')
            return {'kind':'dict','items':{k:typed_state(v,arrays,path+(k,)) for k,v in value.items()}}
        if isinstance(value,(list,tuple)):
            return {'kind':'list' if isinstance(value,list) else 'tuple','items':[typed_state(x,arrays,path+(i,)) for i,x in enumerate(value)]}
        if value is None:return {'kind':'none'}
        if type(value) in (str,bool,int):return {'kind':type(value).__name__,'value':value}
        if type(value) is float:return {'kind':'float','value':safe_values(value),'float64_bits':struct.pack('>d',value).hex()}
        raise ValueError('Unsupported physics leaf: '+type(value).__name__)
    key=array_key(('physics',)+path);require(key not in arrays,'Physics array-key collision')
    arrays[key]=own
    return {'kind':kind,'record':rec,'archive_key':key,'array_dtype':own.dtype.str,'values':safe_values(own.tolist())}


def paths(directory,step):
    require(type(step) is int and 0<=step<=59,'Frame out of diagnostic scope')
    root=Path(directory)/'frames'
    return root/f'{step:03d}-physics.json',root/f'{step:03d}-observations.npz',root/f'{step:03d}-record.json'


def snapshot(directory,step,task,obs,expected):
    """Capture all physical-state fields and all returned sensor modalities once."""
    require(isinstance(obs,dict) and isinstance(obs.get('sensor_data'),dict),'Missing sensor_data mapping')
    sensors=obs['sensor_data'];require(set(sensors)==set(expected) and len(sensors)==5,'Five-camera coverage drift')
    # Validate keys before any copy, no missing-as-None equivalence.
    for uid,values in sensors.items():
        require(isinstance(values,dict) and set(values)==set(expected[uid]),'Sensor key coverage drift: '+uid)
    state_path,npz_path,record_path=paths(directory,step);state_path.parent.mkdir(exist_ok=True)
    arrays={};physics=typed_state(task.get_state_dict(),arrays)
    sensor_records={};orders={}
    for uid,values in sensors.items():
        orders[uid]=list(values);sensor_records[uid]={}
        for key,value in values.items():
            record,own=readback.tensor_record(value)
            require(record['metadata']==expected[uid][key],'Sensor tensor representation drift: '+uid+'/'+key)
            archive_key=array_key(('sensor',uid,key));require(archive_key not in arrays,'Sensor archive-key collision')
            arrays[archive_key]=own
            sensor_records[uid][key]={**record,'archive_key':archive_key,'array_dtype':own.dtype.str}
    write(state_path,physics)
    # Stored ZIP, not compression: preserve exact numeric array bytes, no pickle.
    with npz_path.open('xb') as f:np.savez(f,**arrays)
    frame={'step':step,'sensor_order':list(sensors),'modality_order':orders,'sensors':sensor_records,
           'physics_sha256':sha(state_path),'npz_sha256':sha(npz_path),'npz_allow_pickle':False,
           'array_keys':list(arrays),'additional_sampling_changes_wall_timing':True}
    write(record_path,frame)
    return {'step':step,'record_sha256':sha(record_path),'physics_sha256':frame['physics_sha256'],'npz_sha256':frame['npz_sha256']}


def leaf_records(node):
    if node['kind']=='dict':
        for value in node['items'].values():yield from leaf_records(value)
    elif node['kind'] in ('list','tuple'):
        for value in node['items']:yield from leaf_records(value)
    elif 'archive_key' in node:yield node


def load_frame(directory,entry):
    state_path,npz_path,record_path=paths(directory,entry['step'])
    require(sha(record_path)==entry['record_sha256'],'Frame record changed')
    record=json.loads(record_path.read_text());physics=json.loads(state_path.read_text())
    require(record['step']==entry['step'] and record['npz_allow_pickle'] is False,'Frame identity drift')
    require(sha(state_path)==entry['physics_sha256']==record['physics_sha256'],'Physics file changed')
    require(sha(npz_path)==entry['npz_sha256']==record['npz_sha256'],'NPZ file changed')
    # Materialize one frame only; caller releases it before the next frame.
    with np.load(npz_path,allow_pickle=False) as data:
        require(set(data.files)==set(record['array_keys']) and len(data.files)==len(record['array_keys']),'NPZ array coverage drift')
        arrays={key:data[key] for key in data.files}
    records=[(n['archive_key'],n['array_dtype'],n['record']) for n in leaf_records(physics)]
    records += [(v['archive_key'],v['array_dtype'],v) for cam in record['sensors'].values() for v in cam.values()]
    require(len(records)==len(arrays) and {x[0] for x in records}==set(arrays),'Payload/metadata coverage mismatch')
    for key,dtype,meta in records:
        arr=arrays[key];require(arr.dtype.kind in 'buif' and arr.dtype.str==dtype and list(arr.shape)==meta['metadata']['shape'],'Stored array representation mismatch')
        require(hashlib.sha256(arr.tobytes(order='C')).hexdigest()==meta['data_sha256'],'Stored array differs from sampled data')
    return record,physics,arrays


def compare(directory_a,entry_a,directory_b,entry_b):
    require(entry_a['step']==entry_b['step'],'Frame pairing mismatch')
    a,pa,aa=load_frame(directory_a,entry_a);b,pb,ab=load_frame(directory_b,entry_b)
    require(set(a['sensors'])==set(b['sensors']) and len(a['sensors'])==5,'Five-camera pairing mismatch')
    keys_equal=(a['sensor_order']==b['sensor_order'] and a['modality_order']==b['modality_order'] and set(aa)==set(ab))
    bits_equal=keys_equal and all(aa[k].dtype==ab[k].dtype and aa[k].shape==ab[k].shape and aa[k].tobytes(order='C')==ab[k].tobytes(order='C') for k in aa)
    fields_equal=a['sensors']==b['sensors']
    physics_equal=pa==pb # tensor hashes and scalar bit fields preserve NaNs/Inf/signed zero
    return {'step':a['step'],'typed_physics_equal':physics_equal,'sensor_metadata_and_hashes_equal':fields_equal,
            'all_array_bits_equal':bits_equal,'camera_key_order_equal':keys_equal,
            'passed':physics_equal and fields_equal and bits_equal and keys_equal}
